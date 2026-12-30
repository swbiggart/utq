# SPDX-License-Identifier: Apache-2.0
"""CLI handlers for `search`, `index build/verify/stats`, and `trace-router` (stdlib-only)."""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any

from .._cli_util import check_discovery_approval, CliUsageError, normalize_torch_device, resolve_progress_jsonl
from .._core.encode_tui import EncodeProgressTUI, StageSpec
from .._core.env import env_str
from ..index import (
    build_utq_index,
    compute_source_stats,
    format_search_table,
    search_utq_models,
    trace_router_profile,
    verify_utq_index,
)


def _read_config_from_dir(path_raw: str | pathlib.Path | None) -> dict[str, Any] | None:
    if not path_raw:
        return None
    p = pathlib.Path(path_raw).expanduser()
    cfg_p = p / "config.json" if p.is_dir() else None
    if cfg_p is None or not cfg_p.is_file():
        return None
    try:
        obj = json.loads(cfg_p.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _discover_index_model_config(
    args: argparse.Namespace,
    index_doc: dict[str, Any],
    *,
    allow_local: bool = True,
) -> dict[str, Any] | None:
    for cand in (getattr(args, "base_dir", None), getattr(args, "local_checkpoint", None)):
        if (cfg := _read_config_from_dir(cand)) is not None:
            return cfg
    if isinstance(index_doc.get("model_config"), dict):
        return index_doc["model_config"]
    if allow_local:
        for src in index_doc.get("sources") or ():
            if isinstance(src, dict) and src.get("local_dir"):
                if (cfg := _read_config_from_dir(src["local_dir"])) is not None:
                    return cfg
    return None


def _resolve_hf_token() -> str | None:
    tok = env_str("HF_TOKEN") or env_str("HUGGING_FACE_HUB_TOKEN")
    if tok:
        return tok
    try:
        from huggingface_hub import get_token

        return get_token()
    except Exception:
        return None


def _cmd_search(args: argparse.Namespace) -> int:
    from ..allocate.vram_budget import (
        attach_search_memory_budget,
        resolve_vram_budget_from_args,
        validate_vram_budget_cli_flags,
    )

    try:
        validate_vram_budget_cli_flags(args)
    except ValueError as exc:
        raise CliUsageError(str(exc)) from exc

    cfg_dir_raw = getattr(args, "config_dir", None)
    bm = getattr(args, "base_model", None)
    if bm and pathlib.Path(str(bm)).expanduser().is_dir():
        raise CliUsageError(
            f"BASE_MODEL {bm!r} is a local directory; pass a Hub repo ID (e.g. org/Model) "
            "and use --config-dir DIR for local hardware-budget geometry"
        )
    if cfg_dir_raw is not None and getattr(args, "device_memory_gib", None) is None:
        raise CliUsageError("--config-dir requires --device-memory-gib")

    budget: dict[str, Any] | None = None
    if getattr(args, "device_memory_gib", None) is not None:
        cfg_hint: dict[str, Any] | None = None
        if cfg_dir_raw is not None:
            cdp = pathlib.Path(str(cfg_dir_raw)).expanduser()
            if not cdp.is_dir() or not (cdp / "config.json").is_file():
                raise CliUsageError(f"--config-dir must be a directory containing config.json: {cdp}")
            cfg_hint = _read_config_from_dir(cdp)
            if cfg_hint is None:
                raise CliUsageError(f"Could not parse valid JSON object from {cdp / 'config.json'}")
        elif bm and "/" in str(bm) and not str(bm).startswith((".", "/", "~")):
            try:
                from huggingface_hub import hf_hub_download

                cfg_file = hf_hub_download(repo_id=str(bm), filename="config.json", token=_resolve_hf_token())
                parsed = json.loads(pathlib.Path(cfg_file).read_text(encoding="utf-8"))
                if isinstance(parsed, dict):
                    cfg_hint = parsed
            except Exception as exc:
                raise CliUsageError(
                    f"Could not fetch config.json for {bm!r} ({exc}); pass --config-dir DIR"
                ) from exc
        if cfg_hint is None:
            raise CliUsageError(
                "--device-memory-gib on `utq search` requires model geometry; "
                "pass --config-dir DIR or a Hub repo ID as BASE_MODEL"
            )
        try:
            budget = resolve_vram_budget_from_args(args, config=cfg_hint)
        except ValueError as exc:
            raise CliUsageError(str(exc)) from exc

    progress_jsonl = resolve_progress_jsonl(args, "utq search(--progress-jsonl)")
    is_json = bool(getattr(args, "json", False))
    no_tui = bool(getattr(args, "no_tui", False)) or is_json
    with EncodeProgressTUI(
        title="utq search",
        subtitle=str(getattr(args, "base_model", None) or "all models"),
        backend="hub",
        stages=[StageSpec("search", "Search Hub", total=0, unit="")],
        no_tui=no_tui,
        quiet=is_json,
        progress_jsonl=progress_jsonl,
    ) as tui:
        tui.start_stage("search", detail=str(getattr(args, "base_model", None) or ""))
        res = search_utq_models(
            base_model=getattr(args, "base_model", None),
            author=getattr(args, "author", None),
            compat_id=getattr(args, "compat_id", None),
            limit=int(getattr(args, "limit", 50)),
        )
        tui.finish_stage("search", ok=True, detail=f"{res.get('total_repos', 0)} repos")

    if budget is not None:
        res = attach_search_memory_budget(res, budget)

    if is_json:
        print(json.dumps(res, indent=2))
    else:
        print(format_search_table(res))
        if isinstance(res.get("memory_budget"), dict):
            mb = res["memory_budget"]
            safe_g = mb["safe_weight_budget_bytes"] / float(1 << 30)
            kv_g = mb["kv_cache_bytes"] / float(1 << 30)
            ov_g = mb["runtime_overhead_bytes"] / float(1 << 30)
            print(
                f"\nHardware budget (TP={mb['tensor_parallel_size']}, "
                f"max_len={mb['max_model_len']}, kv={mb['kv_cache_dtype']}): "
                f"safe weights <= {safe_g:.2f} GiB (KV {kv_g:.2f} GiB, runtime {ov_g:.2f} GiB)"
            )
    return 0


def _cmd_index_build(args: argparse.Namespace) -> int:
    sources = list(getattr(args, "source", None) or [])
    if not sources:
        raise CliUsageError("utq index build requires at least one --source <dir|owner/repo>")
    progress_jsonl = resolve_progress_jsonl(args, "utq index build(--progress-jsonl)")
    is_json = bool(getattr(args, "json", False))
    no_tui = bool(getattr(args, "no_tui", False)) or is_json
    base_comps = None
    if getattr(args, "base_components", None):
        base_comps = json.loads(pathlib.Path(args.base_components).expanduser().read_text(encoding="utf-8"))
    dom_profs = None
    if getattr(args, "domain_profiles", None):
        dom_profs = json.loads(pathlib.Path(args.domain_profiles).expanduser().read_text(encoding="utf-8"))
    with EncodeProgressTUI(
        title="utq index build",
        subtitle=f"{len(sources)} sources",
        backend="cpu",
        stages=[StageSpec("build", "Build index", total=len(sources), unit="sources")],
        no_tui=no_tui,
        quiet=is_json,
        progress_jsonl=progress_jsonl,
    ) as tui:
        tui.start_stage("build", total=len(sources))
        doc = build_utq_index(
            sources,
            out_path=args.output,
            expert_hashes_out=getattr(args, "expert_hashes_out", None),
            base_model=getattr(args, "base_model", None),
            base_dir=getattr(args, "base_dir", None),
            author=getattr(args, "author", None),
            base_components=base_comps,
            domain_profiles=dom_profs,
            allow_cross_author=bool(getattr(args, "allow_cross_author", False)),
            hf_token=_resolve_hf_token(),
        )
        tui.finish_stage("build", ok=True, done=len(doc["sources"]))
    if is_json:
        print(json.dumps(doc, indent=2))
    else:
        print(
            f"Wrote {doc['schema_version']} ({len(doc['sources'])} sources, "
            f"compat={doc['compat_fingerprint'][:16]}) -> {args.output}"
        )
    return 0


def _cmd_index_tune(args: argparse.Namespace) -> int:
    from contextlib import redirect_stdout
    from dataclasses import fields

    from ..index import TuneConfig, TuneUsageError, tune_index
    from .cmd_publish import _scan
    from .common import _parse_gpus_arg

    opts = {f.name: getattr(args, f.name) for f in fields(TuneConfig)}
    if (args.branches_dir is None) != (args.carriers is None):
        raise CliUsageError("Supply --branches-dir and --carriers together")
    carriers = list(args.dense_carrier or ())
    if args.carriers is not None:
        for raw in args.carriers.split(","):
            name = raw.strip()
            if not name or name in (".", "..") or pathlib.Path(name).name != name:
                raise CliUsageError("Expected plain directory names in --carriers")
            carriers.append(args.branches_dir / name)
    opts.update(gpus=tuple(_parse_gpus_arg(args.gpus) or ()), dense_carrier=tuple(carriers),
                source=tuple(args.source or ()))
    with redirect_stdout(sys.stderr):
        try:
            report = tune_index(TuneConfig(**opts), scan=_scan)
        except TuneUsageError as exc:
            raise CliUsageError(str(exc)) from exc
    if args.json or args.dry_run:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        winner = report["winner"]
        print(f"Selected {winner['tag']} at {winner['vram_gib']:.6f} GiB, KL {winner['macro_kl']:.6g} -> {args.output}")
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
    dev = normalize_torch_device(getattr(args, "device", "auto"), "--device") or "auto"
    progress_jsonl = resolve_progress_jsonl(args, "utq index stats(--progress-jsonl)")
    is_json = bool(getattr(args, "json", False))
    no_tui = bool(getattr(args, "no_tui", False)) or is_json
    with EncodeProgressTUI(
        title="utq index stats",
        subtitle=pathlib.Path(args.source_dir).name,
        backend=dev,
        stages=[StageSpec("stats", "Compute stats", total=0, unit="layers")],
        no_tui=no_tui,
        quiet=is_json,
        progress_jsonl=progress_jsonl,
    ) as tui:
        tui.start_stage("stats", detail=dev)

        def _on_prog(done: int, total: int, detail: str) -> None:
            tui.update_stage("stats", done=done, total=total, detail=detail)

        doc = compute_source_stats(
            args.source_dir,
            high_ref_dir=getattr(args, "ref_dir", None),
            overwrite=getattr(args, "overwrite", False),
            hessian_dir=getattr(args, "hessian_dir", None),
            out_path=getattr(args, "output", None),
            base_model=getattr(args, "base_model", None),
            device=dev,
            on_progress=_on_prog,
        )
        n_layers = len(doc["layers"])
        tui.update_stage("stats", done=n_layers, total=n_layers)
        tui.finish_stage("stats", ok=True, done=n_layers)
    if is_json:
        print(json.dumps(doc, indent=2))
    else:
        print(
            f"Computed {doc['schema_version']} ({len(doc['layers'])} layers, source={doc['metric_source']}, "
            f"compat={doc['compat_fingerprint'][:16]})"
        )
    return 0


def _cmd_trace_router(args: argparse.Namespace) -> int:
    check_discovery_approval(args, args.model_dir)
    raw_md = getattr(args, "max_docs", None)
    dev = normalize_torch_device(getattr(args, "device", "auto"), "--device") or "auto"
    progress_jsonl = resolve_progress_jsonl(args, "utq trace-router(--progress-jsonl)")
    is_json = bool(getattr(args, "json", False))
    no_tui = bool(getattr(args, "no_tui", False)) or is_json
    with EncodeProgressTUI(
        title="utq trace-router",
        subtitle=str(getattr(args, "name", "custom")),
        backend=dev,
        stages=[StageSpec("trace", "Trace router", total=int(raw_md) if raw_md is not None else 0, unit="docs")],
        no_tui=no_tui,
        quiet=is_json,
        progress_jsonl=progress_jsonl,
    ) as tui:
        tui.start_stage("trace", detail=str(args.prompts))
        doc = trace_router_profile(
            args.model_dir,
            args.prompts,
            out_path=args.output,
            profile_name=str(getattr(args, "name", "custom")),
            max_docs=int(raw_md) if raw_md is not None else None,
            max_tokens=int(getattr(args, "max_tokens_per_doc", 1024)),
            device=dev,
            trust_remote_code=bool(getattr(args, "trust_remote_code", False)),
        )
        tui.finish_stage("trace", ok=True, detail=f"{doc['tokens_traced']} tok")
    if is_json:
        print(json.dumps(doc, indent=2))
    else:
        print(
            f"Traced {doc['tokens_traced']} tokens across {len(doc['layers'])} MoE layers "
            f"(profile={doc['profile_name']!r}) -> {args.output}"
        )
    return 0


__all__ = [
    "_cmd_index_build",
    "_cmd_index_stats",
    "_cmd_index_verify",
    "_cmd_index_tune",
    "_cmd_search",
    "_cmd_trace_router",
    "_resolve_hf_token",
]
