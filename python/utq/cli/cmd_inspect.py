# SPDX-License-Identifier: Apache-2.0
"""Command handlers for `codebooks`, `inspect`, `verify`, `finalize`, `plan`, and `build-encoder`."""
from __future__ import annotations

import argparse
import json
import math
import pathlib
from typing import Any

from .._cli_util import (
    CliUsageError,
    fmt_size,
    parse_cuda_device_id,
    parse_layer_spec,
    resolve_single_value,
    sgr,
    style_pass,
    style_warn,
    use_color,
)
from ..pack import (
    CB_SPECS,
    finalize_utq_dir,
    inspect_utq_safetensors,
    read_safetensors_header,
    verify_lut_hashes,
    verify_utq_dir,
    verify_utq_safetensors,
)
from ..vision.cli_hooks import preflight_finalize_vision
from ..vision.detect import shard_vision, vision_label
from .plan_render import render_plan
from .toml_config import load_plan_file, write_plan_file


def _dir_has_existing_complete_checkpoint(odir: pathlib.Path) -> bool:
    """Return True iff `odir` already has config.json and at least one passthrough shard."""
    if not (odir / "config.json").is_file():
        return False
    for sp in sorted(odir.glob("*.safetensors")):
        try:
            hdr, _, _ = read_safetensors_header(sp)
        except Exception:
            continue
        meta = hdr.get("__metadata__", {})
        has_trellis = any(k != "__metadata__" and k.endswith(".trellis") for k in hdr)
        if (
            meta.get("utq_role") == "passthrough"
            or (sp.name.startswith(("model-utq-passthrough", "model-utq-ple-")) and not has_trellis)
            or (not sp.name.startswith("model-utq-") and not has_trellis)
        ):
            return True
    return False


def _collect_inspect_bitrate_and_cb(path: pathlib.Path, meta: dict[str, Any]) -> dict[str, Any]:
    """Union rectangular shard metadata with flat per-expert U8 tables for both human and JSON output."""
    rates_x2: set[int] = set()
    raw_rx2 = meta.get("bpw_x2")
    if raw_rx2 is not None:
        try:
            iv = int(str(raw_rx2).strip())
            if iv >= 2:
                rates_x2.add(iv)
        except ValueError:
            pass
    if "bpw_x2_map_json" in meta:
        try:
            rmap = json.loads(meta["bpw_x2_map_json"])
            if isinstance(rmap, dict):
                for v in rmap.values():
                    iv = int(v)
                    if iv >= 2:
                        rates_x2.add(iv)
        except Exception:
            pass

    has_flat = False
    cids: set[int] = set()
    raw_cb = meta.get("codebook_id")
    if raw_cb is not None:
        try:
            cids.add(int(str(raw_cb).strip()))
        except ValueError:
            pass
    if "codebook_map_json" in meta:
        try:
            cmap = json.loads(meta["codebook_map_json"])
            if isinstance(cmap, dict):
                for v in cmap.values():
                    cids.add(int(v))
        except Exception:
            pass

    try:
        hdr, data_start, _ = read_safetensors_header(path)
        flat_pfxs: list[str] = []
        for tname, tinfo in hdr.items():
            if tname == "__metadata__":
                continue
            if tname.endswith(".trellis"):
                sh = tinfo.get("shape") or []
                if sh and int(sh[-1]) >= 8 and int(sh[-1]) % 4 == 0:
                    rates_x2.add(int(sh[-1]) // 4)
            elif tname.endswith(".trellis_flat"):
                has_flat = True
                flat_pfxs.append(tname.removesuffix(".trellis_flat"))
        if flat_pfxs:
            with path.open("rb") as fh:
                for pfx in flat_pfxs:
                    rk = f"{pfx}.expert_bpw_x2"
                    ck = f"{pfx}.expert_codebook_id"
                    if rk in hdr and hdr[rk].get("dtype") == "U8":
                        s0, s1 = hdr[rk]["data_offsets"]
                        fh.seek(data_start + int(s0))
                        for b in fh.read(int(s1) - int(s0)):
                            if b >= 2:
                                rates_x2.add(int(b))
                    if ck in hdr and hdr[ck].get("dtype") == "U8":
                        s0, s1 = hdr[ck]["data_offsets"]
                        fh.seek(data_start + int(s0))
                        for b in fh.read(int(s1) - int(s0)):
                            cids.add(int(b))
    except Exception:
        pass

    sorted_rates = sorted(rates_x2)
    sorted_cids = sorted(cids)
    cb_names = [CB_SPECS[c][0] if c in CB_SPECS else f"cb{c}" for c in sorted_cids]

    if len(sorted_rates) == 1:
        rx2 = sorted_rates[0]
        rate_str = f"per-expert ({rx2 / 2.0:.1f} bpw)" if has_flat else f"{rx2 / 2.0:.1f} bpw"
    elif len(sorted_rates) > 1:
        lo, hi = sorted_rates[0], sorted_rates[-1]
        prefix = "per-expert" if has_flat else "mixed"
        rate_str = f"{prefix} ({lo / 2.0:.1f}-{hi / 2.0:.1f} bpw)"
    elif has_flat:
        rate_str = "per-expert mixed bpw"
    elif meta.get("utq_role") == "passthrough":
        rate_str = "passthrough (unquantized)"
    else:
        rate_str = "unquantized"

    if len(sorted_cids) == 1:
        cid = sorted_cids[0]
        cb_str: str | None = f"{cb_names[0]} (id={cid})"
    elif len(sorted_cids) > 1:
        cb_str = f"mixed ({', '.join(cb_names)})"
    else:
        cb_str = None

    return {
        "bpw_x2_set": sorted_rates,
        "bpw_set": [round(r / 2.0, 1) for r in sorted_rates],
        "codebook_id_set": sorted_cids,
        "codebooks": cb_names,
        "has_per_expert": has_flat,
        "bitrate": rate_str,
        "codebook": cb_str,
    }


def _format_inspect_bitrate_and_cb(
    path: pathlib.Path, meta: dict[str, Any]
) -> tuple[str, str | None]:
    """Compute crisp human-readable bitrate and codebook labels without ever emitting `0.0b`."""
    summary = _collect_inspect_bitrate_and_cb(path, meta)
    return str(summary["bitrate"]), summary["codebook"]


def _cmd_lut_hashes(args: argparse.Namespace) -> int:
    hashes = verify_lut_hashes()
    if getattr(args, "json", False):
        payload = {
            "ok": True,
            "codebooks": {
                str(cid): {
                    "codebook_id": cid,
                    "name": CB_SPECS[cid][0],
                    "entries": CB_SPECS[cid][1] * 2,
                    "shift": CB_SPECS[cid][2],
                    "sha256": h,
                }
                for cid, h in hashes.items()
            },
        }
        print(json.dumps(payload, indent=2))
        return 0
    for cid, h in hashes.items():
        name, half, shift = CB_SPECS[cid]
        print(f"codebook_id={cid} name={name:12s} entries={half * 2:4d} shift={shift} sha256={h}")
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    p = pathlib.Path(args.path)
    if not p.exists():
        raise FileNotFoundError(f"Shard file does not exist: {p}")
    if p.is_dir():
        from ._active_bytes import inspect_directory
        print(inspect_directory(p, sha256=args.sha256, as_json=args.json))
        return 0
    info = inspect_utq_safetensors(p, compute_sha256=bool(args.sha256))
    meta = info.get("metadata") or {}
    prec = _collect_inspect_bitrate_and_cb(p, meta)
    vision, has_vision = shard_vision(p, meta)
    info.update(prec, vision_quantization=vision)
    if args.json:
        print(json.dumps(info, indent=2))
        return 0

    tty = use_color()

    def _kv(label: str, val: str) -> str:
        return sgr(f"{label:<18}", "dim", enabled=tty) + val

    fmt = str(meta.get("format") or meta.get("schema_version") or "safetensors")
    rate_str = str(prec["bitrate"])
    cb_str = prec["codebook"]
    if info["aligned_16kb"]:
        align_str = (
            sgr("16 KiB", "green_bold", enabled=tty)
            + sgr(f" (data_start={info['data_start']})", "dim", enabled=tty)
        )
    else:
        align_str = (
            sgr("unaligned", "yellow", enabled=tty)
            + sgr(f" (data_start={info['data_start']}; 16 KiB recommended for zero-copy mmap)", "dim", enabled=tty)
        )
    lines = [
        _kv("File:", sgr(p.name, "bold", enabled=tty)),
        _kv("Format:", sgr(fmt, "cyan", enabled=tty)),
        _kv("Size:", sgr(fmt_size(int(info["file_bytes"])), "bold", enabled=tty)),
        _kv("Tensors:", str(int(info["n_tensors"]))),
        _kv("Precision:", sgr(rate_str, "magenta_bold", enabled=tty)),
    ]
    if cb_str is not None:
        lines.append(_kv("Codebook:", cb_str))
    if has_vision:
        lines.append(_kv("Vision:", vision_label(vision)))
    lines.append(_kv("Alignment:", align_str))
    if args.sha256 and info.get("sha256"):
        lines.append(_kv("SHA-256:", sgr(str(info["sha256"]), "dim", enabled=tty)))
    print("\n".join(lines))
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    from .._checkpoint import checkpoint_path
    target = checkpoint_path(args.path)
    if not target.exists():
        raise FileNotFoundError(f"Path does not exist: {target}")

    if target.is_dir() and (target / "utq_config.json").is_file():
        res = verify_utq_dir(
            target,
            strict_utq=True,
            strict_align=args.strict_align,
            verify_hashes=args.check_sha256,
            allow_empty_passthrough=args.allow_empty_passthrough,
        )
        res["sha256_checked"] = bool(args.check_sha256)
        if args.json:
            print(json.dumps(res, indent=2))
            return 0

        tty = use_color()
        n_shards = int(res["n_shards"])
        n_utq = int(res["n_tensors"])
        n_pt = int(res["n_passthrough_tensors"])
        total_t = n_utq + n_pt
        sha_suffix = (
            ", " + sgr("SHA-256 verified", "green", enabled=tty) if args.check_sha256 else ""
        )
        shard_word = "shard" if n_shards == 1 else "shards"
        print(
            f"{style_pass('Verified')} {sgr(str(res['dir']), 'bold', enabled=tty)} — {n_shards} {shard_word}, "
            f"{total_t} tensors ({res['packaging_mode']}: {n_utq} quantized, {n_pt} passthrough){sha_suffix}"
        )
        if args.verbose:
            for sh in res.get("shards", []):
                al = "16 KiB" if sh.get("aligned_16kb") else "unaligned"
                print(
                    f"  {pathlib.Path(sh['path']).name}: "
                    f"{sh['n_tensors']} tensors, {sh['n_trellis']} trellis, {al}"
                )
        for w in res.get("warnings", []):
            print(f"  {style_warn('warning:')} {w}")
        return 0

    if args.check_sha256:
        raise CliUsageError(
            "--check-sha256 requires a checkpoint directory containing utq_config.json. "
            "Use 'utq inspect FILE --sha256' to hash a single shard."
        )

    paths = sorted(target.glob("*.safetensors")) if target.is_dir() else [target]
    if not paths:
        raise FileNotFoundError(f"No .safetensors files found at {target}")
    out = []
    for p in paths:
        res = verify_utq_safetensors(
            p,
            strict_utq=True,
            strict_align=args.strict_align,
        )
        out.append(res)
    if args.json:
        print(
            json.dumps(
                {"ok": True, "sha256_checked": False, "verified": len(out), "shards": out},
                indent=2,
            )
        )
        return 0

    if len(out) == 1:
        r = out[0]
        print(
            f"{style_pass('Verified')} {r['path']} — 1 shard, "
            f"{r['n_tensors']} tensors ({r['n_trellis']} trellis)"
        )
        for w in r.get("warnings", []):
            print(f"  {style_warn('warning:')} {w}")
    else:
        tot_t = sum(int(r["n_tensors"]) for r in out)
        print(f"{style_pass('Verified')} {target} — {len(out)} shards, {tot_t} tensors")
        if args.verbose:
            for r in out:
                al = "16 KiB" if r.get("aligned_16kb") else "unaligned"
                print(
                    f"  {pathlib.Path(r['path']).name}: "
                    f"{r['n_tensors']} tensors, {r['n_trellis']} trellis, {al}"
                )
        for r in out:
            for w in r.get("warnings", []):
                print(f"  {style_warn('warning:')} {pathlib.Path(r['path']).name}: {w}")
    return 0


def _cmd_finalize(args: argparse.Namespace) -> int:
    target_dir = getattr(args, "dir_pos", None)
    if not target_dir:
        raise CliUsageError(
            "specify the shard directory via DIR (e.g. 'utq finalize ./out --base-dir ./base')"
        )
    base_dir = getattr(args, "base_dir", None)
    ple_dir = getattr(args, "ple_dir", None)
    passthrough_quant = getattr(args, "passthrough_quant", "none")
    ple_quant = getattr(args, "ple_quant", "none")
    mtp_quant = getattr(args, "mtp_quant", "none")
    req_mode = getattr(args, "mode", None)
    exp_layers = parse_layer_spec(args.expected_layers, "--expected-layers")
    odir = pathlib.Path(target_dir)
    if not odir.is_dir():
        raise FileNotFoundError(f"Output directory does not exist: {odir}")
    if bool(getattr(args, "repackage_ple", False)):
        from .cmd_repackage import run_repackage_ple_cli

        return run_repackage_ple_cli(args, odir)

    if ple_dir is not None and (base_dir is None or (req_mode is not None and req_mode != "complete")):
        raise CliUsageError("--ple-dir requires --base-dir DIR and --mode complete")
    if (passthrough_quant != "none" or ple_quant != "none" or mtp_quant != "none") and (
        base_dir is None or (req_mode is not None and req_mode != "complete")
    ):
        raise CliUsageError("--passthrough-quant/--ple-quant/--mtp-quant require --base-dir DIR and --mode complete")

    eff_mode = req_mode if req_mode is not None else ("complete" if base_dir is not None else "overlay")
    has_existing_complete = _dir_has_existing_complete_checkpoint(odir)
    if req_mode == "overlay" and has_existing_complete:
        raise CliUsageError(
            f"cannot finalize existing complete checkpoint {odir} with --mode overlay; "
            "omit --mode or pass --mode complete to preserve complete packaging, or remove passthrough shards first"
        )
    if eff_mode == "complete":
        if base_dir is None and not has_existing_complete:
            raise CliUsageError(
                "--mode complete requires --base-dir DIR when finalizing a quantized-only directory"
            )
        complete_from = base_dir
        model_dir_arg = None
    elif base_dir is None and has_existing_complete:
        complete_from = None
        model_dir_arg = None
    else:
        if base_dir is None:
            raise CliUsageError(
                "--base-dir DIR is required when finalizing a quantized-only directory "
                "(use --mode overlay for overlay provenance, or omit --mode for complete packaging)"
            )
        complete_from = None
        model_dir_arg = base_dir

    aux_xform = aux_rec = aux_ple_fn = None
    if passthrough_quant != "none" or mtp_quant != "none":
        from ..index.aux_repack import build_aux_passthrough_transformer

        aux_xform, aux_rec = build_aux_passthrough_transformer(
            passthrough_quant=passthrough_quant, mtp_quant=mtp_quant
        )
    if ple_quant == "nf4_gs64":
        from ..index.aux_repack import stage_nf4_ple_shards

        aux_ple_fn = stage_nf4_ple_shards

    try:
        plan_obj = load_plan_file(args.plan) if args.plan else None
    except (ValueError, OSError) as exc:
        raise CliUsageError(f"Invalid --plan {args.plan}: {exc}") from exc
    preflight_finalize_vision(odir, base_dir, exclude_prefixes=args.exclude_prefix, complete=complete_from is not None)
    summary = finalize_utq_dir(
        odir,
        model_dir=model_dir_arg,
        plan=plan_obj,
        expected_layers=exp_layers,
        require_license=not args.allow_missing_license,
        allow_partial=args.allow_partial,
        complete_from=complete_from,
        base_revision=args.base_revision,
        exclude_prefixes=args.exclude_prefix or None,
        allow_empty_passthrough=args.allow_empty_passthrough,
        ple_dir=ple_dir,
        aux_transform_fn=aux_xform,
        aux_recorded_out=aux_rec,
        aux_ple_stage_fn=aux_ple_fn,
    )
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        n_s = int(summary["n_shards"])
        shard_word = "shard" if n_s == 1 else "shards"
        print(
            f"Finalized {summary['out_dir']} ({summary['packaging_mode']}) — "
            f"{n_s} {shard_word} ({summary['n_utq_shards']} quantized, {summary['n_passthrough_shards']} passthrough), "
            f"{summary['n_tensors']} quantized + {summary['n_passthrough_tensors']} passthrough tensors, "
            f"{fmt_size(int(summary['total_bytes']))}"
        )
    return 0


def _cmd_plan(args: argparse.Namespace) -> int:
    if args.kv_gib < 0.0 or not math.isfinite(args.kv_gib):
        raise CliUsageError(f"--kv-gib must be a finite number >= 0, got {args.kv_gib}")
    if args.fixed_overhead_gib < 0.0 or not math.isfinite(args.fixed_overhead_gib):
        raise CliUsageError(f"--fixed-overhead-gib must be a finite number >= 0, got {args.fixed_overhead_gib}")
    if args.target_gib is not None and (not math.isfinite(args.target_gib) or args.target_gib <= 0.0):
        raise CliUsageError(f"--target-gib must be a positive finite number, got {args.target_gib}")

    has_index = bool(getattr(args, "index", None))
    has_source = bool(getattr(args, "source", None))
    has_model = bool(getattr(args, "model_pos", None) or getattr(args, "model_dir", None))
    if has_index and has_source:
        raise CliUsageError("cannot combine --index and --source; pass either --index or repeatable --source")
    if (has_index or has_source) and has_model:
        raise CliUsageError(
            "cannot combine positional MODEL / --model-dir with --index or --source; "
            "use either a local base checkpoint or source-index planning"
        )
    plan_mode = getattr(args, "mode", "standard") or "standard"
    raw_excl = getattr(args, "exclude_proj", None)
    profile = getattr(args, "plan_profile", None)
    args.granularity = args.granularity or ("projection" if profile else "layer")
    if has_index or has_source:
        if profile:
            raise CliUsageError("--plan-profile requires checkpoint headers and cannot use --index or --source")
        if plan_mode != "standard" or raw_excl:
            raise CliUsageError("--mode and --exclude-proj apply only to local planning, not --index/--source")
        from .cmd_index import _cmd_plan_source

        return _cmd_plan_source(args)
    if all(v is None for v in (args.target_bpw, args.target_gib, args.targets, args.device_memory_gib)):
        raise CliUsageError("specify --target-bpw, --target-gib, --targets or --device-memory-gib")
    if getattr(args, "granularity", "layer") == "expert":
        raise CliUsageError("--granularity expert requires --index <utq_index.json|owner/repo>")
    model_dir = resolve_single_value(
        ("MODEL", getattr(args, "model_pos", None)),
        ("--model-dir", getattr(args, "model_dir", None)),
        required=True,
        missing_message="specify a source checkpoint via MODEL or -m/--model-dir",
    )
    out_path = getattr(args, "output", None)
    cb_id = getattr(args, "codebook_id", None)

    from ._plan_profiles import plan_checkpoint

    from .._core.discovery import normalize_exclude_proj
    try:
        excl = normalize_exclude_proj(raw_excl)
    except ValueError as exc:
        raise CliUsageError(str(exc)) from exc
    plan_excl = tuple(dict.fromkeys((*excl, "linear_attn.out_proj"))) if plan_mode == "sequential" else excl
    common = {
        "kv_gib": args.kv_gib, "fixed_overhead_gib": args.fixed_overhead_gib,
        "scope": args.scope, "granularity": args.granularity,
        "min_bpw": 2.0 if args.min_bpw is None else args.min_bpw,
        "max_bpw": 6.0 if args.max_bpw is None else args.max_bpw,
        "sensitivity": args.sensitivity, "sensitivity_combine": getattr(args, "sensitivity_combine", "max"),
        "gamma": args.gamma, "distortion_curve": getattr(args, "distortion_curve", "power"),
        "pin_spec": args.pin, "offload_patterns": list(args.offload_pattern or []) or None,
        "min_predicted_gain_pct": args.min_predicted_gain, "cb_id_override": cb_id,
        "embed_bpw": getattr(args, "embed_bpw", None), "lm_head_bpw": getattr(args, "lm_head_bpw", None),
        "exclude_proj": plan_excl or None, "profile": profile,
    }
    from ..allocate.vram_budget import (
        DEFAULT_GPU_MEMORY_UTILIZATION,
        validate_vram_budget_cli_flags,
    )

    try:
        validate_vram_budget_cli_flags(args)
    except ValueError as exc:
        raise CliUsageError(str(exc)) from exc
    if args.targets is not None:
        if getattr(args, "device_memory_gib", None) is not None:
            raise CliUsageError("cannot combine --targets with --device-memory-gib")
        raw_parts = [x.strip() for x in args.targets.split(",")]
        if not raw_parts or any(not x for x in raw_parts):
            raise CliUsageError(f"invalid --targets {args.targets!r}: expected comma-separated positive numbers")
        try:
            tvals = [float(x) for x in raw_parts]
        except ValueError as exc:
            raise CliUsageError(f"invalid --targets {args.targets!r}: {exc}") from exc
        if any(not math.isfinite(v) or v <= 0.0 for v in tvals):
            raise CliUsageError(f"invalid --targets {args.targets!r}: all targets must be positive numbers")
        mode = "target_bpw" if args.targets_mode == "bpw" else "target_gib"
        result = plan_checkpoint(model_dir, targets=tvals, mode=mode, **common)
    else:
        raw_tp = getattr(args, "tensor_parallel_size", None)
        raw_kv = getattr(args, "kv_cache_dtype", None)
        raw_util = getattr(args, "gpu_memory_utilization", None)
        try:
            result = plan_checkpoint(
                model_dir,
                target_gib=args.target_gib,
                target_bpw=args.target_bpw,
                device_memory_gib=getattr(args, "device_memory_gib", None),
                max_model_len=getattr(args, "max_model_len", None),
                tensor_parallel_size=1 if raw_tp is None else int(raw_tp),
                kv_cache_dtype="fp8" if raw_kv is None else str(raw_kv),
                gpu_memory_utilization=DEFAULT_GPU_MEMORY_UTILIZATION if raw_util is None else float(raw_util),
                reserve_gib=getattr(args, "reserve_gib", None),
                **common,
            )
        except ValueError as exc:
            if getattr(args, "device_memory_gib", None) is not None and any(
                k in str(exc)
                for k in (
                    "--device-memory-gib",
                    "--max-model-len",
                    "--tensor-parallel-size",
                    "--kv-cache-dtype",
                    "--gpu-memory-utilization",
                    "--reserve-gib",
                    "Cannot combine --device-memory-gib",
                    "Cannot compute --device-memory-gib",
                    "Unsupported tensor-parallel",
                )
            ):
                raise CliUsageError(str(exc)) from exc
            raise

    if out_path:
        write_plan_file(out_path, result)

    if args.json:
        print(json.dumps(result, indent=2))
        return 0

    print(render_plan(result, saved_path=out_path, verbose=args.verbose))
    return 0


def _cmd_build_encoder(args: argparse.Namespace) -> int:
    device_id = parse_cuda_device_id(args.device, "--device")
    if args.arch is not None and not str(args.arch).strip():
        raise CliUsageError("--arch must not be empty (e.g. sm_89, sm_90a, sm_120a)")
    from ..encode.cuda import ensure_libutq_enc

    so = ensure_libutq_enc(device_id=device_id, arch=args.arch)
    if args.json:
        print(json.dumps({"ok": True, "path": str(so)}, indent=2))
    else:
        print(str(so))
    return 0


__all__ = [
    "_cmd_build_encoder",
    "_cmd_finalize",
    "_cmd_inspect",
    "_cmd_lut_hashes",
    "_cmd_plan",
    "_cmd_verify",
    "_dir_has_existing_complete_checkpoint",
    "_format_inspect_bitrate_and_cb",
]
