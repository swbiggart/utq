# SPDX-License-Identifier: Apache-2.0
"""CLI handlers for `search`, `index`, `trace-router`, `mix`, and UTQ Index `plan`."""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import tempfile
from typing import Any

from .._cli_util import CliUsageError
from .._core.env import env_str
from .._core.paths import write_json_atomic
from ..allocate import bpw_to_bpw_x2, plan_source_mix
from ..pack import canonical_json_sha256
from ..pack.index_schemas import budget_component_warnings
from ..index import (
    build_utq_index,
    compute_source_stats,
    format_search_table,
    mix_from_recipe,
    plan_exact_per_expert_mix,
    publish_recipe_to_hf,
    search_utq_models,
    trace_router_profile,
    verify_utq_index,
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


def _resolve_hf_token() -> str | None:
    tok = env_str("HF_TOKEN") or env_str("HUGGING_FACE_HUB_TOKEN")
    if tok:
        return tok
    try:
        from huggingface_hub import get_token

        return get_token()
    except Exception:
        return None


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


def _run_source_plan(args: argparse.Namespace, *, force_exact: bool = False) -> tuple[dict[str, Any], bool]:
    idx_arg = getattr(args, "index", None)
    src_arg = getattr(args, "source", None)
    if idx_arg and src_arg:
        raise CliUsageError("cannot combine --index and --source; pass either --index or repeatable --source")
    target_bytes = getattr(args, "target_bytes", None)
    target_gib_raw = getattr(args, "target_gib", None)
    local_ckpt = getattr(args, "local_checkpoint", None)
    min_diff = bool(getattr(args, "minimize_diff", False))
    exp_hashes_arg = getattr(args, "expert_hashes", None)
    if min_diff and not local_ckpt:
        raise CliUsageError("--minimize-diff requires --local-checkpoint DIR")
    if exp_hashes_arg and not local_ckpt:
        raise CliUsageError("--expert-hashes requires --local-checkpoint DIR")
    if local_ckpt and getattr(args, "dense_carrier", None):
        raise CliUsageError("cannot combine --local-checkpoint and --dense-carrier")
    raw_gran = getattr(args, "granularity", None)
    use_exact = (
        force_exact
        or min_diff
        or (bool(local_ckpt) and raw_gran in (None, "expert"))
        or any(
            getattr(args, a, None) is not None
            for a in ("target_bytes", "fixed_non_routed_bytes", "tie_mode", "max_k", "rare_prior")
        )
    )
    if target_bytes is not None and target_gib_raw is not None:
        raise CliUsageError("cannot combine --target-bytes and --target-gib; specify exactly one budget")
    if target_bytes is None and target_gib_raw is None:
        raise CliUsageError("--target-gib (or --target-bytes) is required when planning with --index or --source")
    if target_gib_raw is not None:
        target_gib = float(target_gib_raw)
        if not math.isfinite(target_gib) or target_gib <= 0.0:
            raise CliUsageError(f"--target-gib must be a positive finite number, got {target_gib_raw}")
    else:
        target_gib = None
        if int(target_bytes) <= 0:
            raise CliUsageError(f"--target-bytes must be a positive integer, got {target_bytes}")
    kv_raw = getattr(args, "kv_gib", None)
    kv_gib = 0.0 if kv_raw is None else float(kv_raw)
    if not math.isfinite(kv_gib) or kv_gib < 0.0:
        raise CliUsageError(f"--kv-gib must be a finite number >= 0, got {kv_raw}")
    fixed_raw = getattr(args, "fixed_overhead_gib", None)
    fixed_ov_gib = 0.0 if fixed_raw is None else float(fixed_raw)
    if not math.isfinite(fixed_ov_gib) or fixed_ov_gib < 0.0:
        raise CliUsageError(f"--fixed-overhead-gib must be a finite number >= 0, got {fixed_raw}")

    allow_cross = bool(getattr(args, "allow_cross_author", False))
    tok = _resolve_hf_token()
    index_doc, is_remote = _load_index_source(
        idx_arg,
        src_arg,
        allow_cross_author=allow_cross,
        hf_token=tok,
    )
    rprof: dict[str, Any] | None = None
    rp_path = getattr(args, "router_profile", None)
    if rp_path:
        rprof = json.loads(pathlib.Path(rp_path).expanduser().read_text(encoding="utf-8"))

    comp_ov = _parse_component_overrides(getattr(args, "budget_component", None))
    min_rx2 = bpw_to_bpw_x2(args.min_bpw) if getattr(args, "min_bpw", None) is not None else None
    max_rx2 = bpw_to_bpw_x2(args.max_bpw) if getattr(args, "max_bpw", None) is not None else None
    granularity = str(raw_gran or ("expert" if use_exact else "layer"))
    domain = str(getattr(args, "domain", None) or "general")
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
            max_k=int(getattr(args, "max_k", None) or 2),
            domain=domain,
            router_profile=rprof,
            components=comp_ov or None,
            min_rate_x2=min_rx2,
            max_rate_x2=max_rx2,
            kv_gib=kv_gib,
            fixed_overhead_gib=fixed_ov_gib,
            rare_prior=float(getattr(args, "rare_prior", 0.0) or 0.0),
            allow_cross_author=allow_cross,
            allow_local=not is_remote,
            dense_carrier_dir=getattr(args, "dense_carrier", None),
            local_checkpoint_dir=local_ckpt,
            minimize_diff=min_diff,
            expert_hashes_path=exp_hashes_arg,
        )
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
    if index_doc.get("expert_hashes_sha256"):
        recipe["expert_hashes_sha256"] = str(index_doc["expert_hashes_sha256"])
        recipe["recipe_sha256"] = canonical_json_sha256({k: v for k, v in recipe.items() if k != "recipe_sha256"})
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


def _cmd_search(args: argparse.Namespace) -> int:
    res = search_utq_models(
        base_model=getattr(args, "base_model", None),
        author=getattr(args, "author", None),
        compat_id=getattr(args, "compat_id", None),
        limit=int(getattr(args, "limit", 50)),
    )
    if getattr(args, "json", False):
        print(json.dumps(res, indent=2))
    else:
        print(format_search_table(res))
    return 0


def _cmd_index_build(args: argparse.Namespace) -> int:
    sources = list(getattr(args, "source", None) or [])
    if not sources:
        raise CliUsageError("utq index build requires at least one --source <dir|owner/repo>")
    base_comps = None
    if getattr(args, "base_components", None):
        base_comps = json.loads(pathlib.Path(args.base_components).expanduser().read_text(encoding="utf-8"))
    dom_profs = None
    if getattr(args, "domain_profiles", None):
        dom_profs = json.loads(pathlib.Path(args.domain_profiles).expanduser().read_text(encoding="utf-8"))
    doc = build_utq_index(
        sources,
        out_path=args.output,
        base_model=getattr(args, "base_model", None),
        base_dir=getattr(args, "base_dir", None),
        author=getattr(args, "author", None),
        base_components=base_comps,
        domain_profiles=dom_profs,
        allow_cross_author=bool(getattr(args, "allow_cross_author", False)),
        hf_token=_resolve_hf_token(),
    )
    if getattr(args, "json", False):
        print(json.dumps(doc, indent=2))
    else:
        print(
            f"Wrote {doc['schema_version']} ({len(doc['sources'])} sources, "
            f"compat={doc['compat_fingerprint'][:16]}) -> {args.output}"
        )
    return 0


def _cmd_index_verify(args: argparse.Namespace) -> int:
    res = verify_utq_index(args.index_path, verify_remote=bool(getattr(args, "remote", False)))
    if getattr(args, "json", False):
        print(json.dumps(res, indent=2))
    else:
        print(
            f"PASS: {res['base_model']} ({res['num_sources']} sources, "
            f"{res['checked_shards']} shards verified, compat={res['compat_fingerprint'][:16]})"
        )
    return 0


def _cmd_index_stats(args: argparse.Namespace) -> int:
    doc = compute_source_stats(
        args.source_dir,
        high_ref_dir=getattr(args, "ref_dir", None),
        hessian_dir=getattr(args, "hessian_dir", None),
        out_path=getattr(args, "output", None),
        base_model=getattr(args, "base_model", None),
    )
    if getattr(args, "json", False):
        print(json.dumps(doc, indent=2))
    else:
        print(
            f"Computed {doc['schema_version']} ({len(doc['layers'])} layers, source={doc['metric_source']}, "
            f"compat={doc['compat_fingerprint'][:16]})"
        )
    return 0


def _cmd_trace_router(args: argparse.Namespace) -> int:
    raw_md = getattr(args, "max_docs", None)
    doc = trace_router_profile(
        args.model_dir,
        args.prompts,
        out_path=args.output,
        profile_name=str(getattr(args, "name", "custom")),
        max_docs=int(raw_md) if raw_md is not None else None,
        max_tokens=int(getattr(args, "max_tokens_per_doc", 1024)),
        device=str(getattr(args, "device", "auto")),
        trust_remote_code=bool(getattr(args, "trust_remote_code", False)),
    )
    if getattr(args, "json", False):
        print(json.dumps(doc, indent=2))
    else:
        print(
            f"Traced {doc['tokens_traced']} tokens across {len(doc['layers'])} MoE layers "
            f"(profile={doc['profile_name']!r}) -> {args.output}"
        )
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
            "pass either --recipe FILE or --index/--source with --target-gib"
        )
    if not recipe_arg and not has_direct:
        raise CliUsageError(
            "specify either --recipe FILE (2-step mode) or --index/--source with --target-gib (1-shot mode)"
        )

    if recipe_arg:
        bad_plan_flags: list[str] = []
        for flag, attr in (
            ("--target-gib", "target_gib"),
            ("--target-bytes", "target_bytes"),
            ("--fixed-non-routed-bytes", "fixed_non_routed_bytes"),
            ("--tie-mode", "tie_mode"),
            ("--max-k", "max_k"),
            ("--rare-prior", "rare_prior"),
            ("--kv-gib", "kv_gib"),
            ("--fixed-overhead-gib", "fixed_overhead_gib"),
            ("--granularity", "granularity"),
            ("--domain", "domain"),
            ("--router-profile", "router_profile"),
            ("--min-bpw", "min_bpw"),
            ("--max-bpw", "max_bpw"),
        ):
            if getattr(args, attr, None) is not None:
                bad_plan_flags.append(flag)
        if getattr(args, "budget_component", None):
            bad_plan_flags.append("--budget-component")
        if bool(getattr(args, "allow_cross_author", False)):
            bad_plan_flags.append("--allow-cross-author")
        if bool(getattr(args, "minimize_diff", False)):
            bad_plan_flags.append("--minimize-diff")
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
    if min_diff and not local_ckpt:
        raise CliUsageError("--minimize-diff requires --local-checkpoint DIR")
    if exp_hashes_arg and not local_ckpt:
        raise CliUsageError("--expert-hashes requires --local-checkpoint DIR")
    if local_ckpt:
        if to_hf:
            raise CliUsageError("--local-checkpoint is only supported for local -o/--output mixing, not --to-hf")
        if getattr(args, "dense_carrier", None):
            raise CliUsageError("cannot combine --local-checkpoint and --dense-carrier")
        if getattr(args, "base_dir", None):
            raise CliUsageError(
                "cannot combine --local-checkpoint and --base-dir "
                "(complete local checkpoint supplies all non-routed weights)"
            )
        if getattr(args, "no_finalize", False):
            raise CliUsageError("cannot combine --local-checkpoint and --no-finalize")

    tok = _resolve_hf_token()
    if recipe_arg:
        if to_hf:
            res = publish_recipe_to_hf(
                recipe_arg,
                to_hf,
                private=not bool(getattr(args, "public", False)),
                hf_token=tok,
                dry_run=bool(getattr(args, "dry_run", False)),
                base_dir=getattr(args, "base_dir", None),
            )
        else:
            assert out_dir is not None
            res = mix_from_recipe(
                recipe_arg,
                out_dir,
                hf_token=tok,
                force=bool(getattr(args, "no_resume", False)),
                dry_run=bool(getattr(args, "dry_run", False)),
                finalize=not bool(getattr(args, "no_finalize", False)),
                base_dir=getattr(args, "base_dir", None),
                dense_carrier_dir=getattr(args, "dense_carrier", None),
                local_checkpoint_dir=local_ckpt,
                expert_hashes_path=exp_hashes_arg,
            )
        print(json.dumps(res, indent=2))
        for w in res.get("warnings") or []:
            print(f"utq mix: warning: {w}", file=sys.stderr)
        return 0

    recipe, is_remote = _run_source_plan(args)
    if to_hf:
        res_mix = publish_recipe_to_hf(
            recipe,
            to_hf,
            private=not bool(getattr(args, "public", False)),
            hf_token=tok,
            dry_run=bool(getattr(args, "dry_run", False)),
            allow_local=not is_remote,
            base_dir=getattr(args, "base_dir", None),
        )
    else:
        assert out_dir is not None
        res_mix = mix_from_recipe(
            recipe,
            out_dir,
            hf_token=tok,
            force=bool(getattr(args, "no_resume", False)),
            dry_run=bool(getattr(args, "dry_run", False)),
            finalize=not bool(getattr(args, "no_finalize", False)),
            allow_local=not is_remote,
            base_dir=getattr(args, "base_dir", None),
            dense_carrier_dir=getattr(args, "dense_carrier", None),
            local_checkpoint_dir=local_ckpt,
            expert_hashes_path=exp_hashes_arg,
        )
    combined = {"plan": recipe, "mix": res_mix}
    if getattr(args, "json", False):
        print(json.dumps(combined, indent=2))
    else:
        verb = "Dry run" if getattr(args, "dry_run", False) else "Mixed"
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
    for w in res_mix.get("warnings") or []:
        print(f"utq mix: warning: {w}", file=sys.stderr)
    return 0
