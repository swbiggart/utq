# SPDX-License-Identifier: Apache-2.0
"""Resource estimates and optional evaluation for the conversion pipeline."""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from .._cli_util import CliUsageError, parse_quantize_device
from .._core.geometry import GIB
from .._core.paths import (
    _check_raw_dotdot_symlinks, _walk_check_no_symlinks, assert_contained_file,
    read_safetensors_header, require_safe_rel_path, write_json_atomic,
)
from .._core.target_coverage import select_unindexed_safetensors
from .._ple_policy import linux_host_ram_gib
from ._convert_helpers import _deepest_existing_ancestor, _is_apple_silicon, _paths_overlap


def validate_corpus_file(raw: str, flag: str) -> Path:
    if not raw.strip():
        raise CliUsageError(f"{flag} must not be empty")
    path = Path(raw.strip()).expanduser()
    if not path.is_file():
        raise CliUsageError(f"{flag} file does not exist: {path}")
    return path


def check_plan_exclude_proj(plan_obj: dict | None, raw_flag: str | None, exclude_proj: tuple[str, ...],
                            replayed_attrs: list[str]) -> None:
    saved_cp = plan_obj.get("convert_params") if isinstance(plan_obj, dict) else None
    if isinstance(saved_cp, dict) and "exclude_proj" in saved_cp and raw_flag is not None:
        from .._core.discovery import normalize_exclude_proj
        if "exclude_proj" not in replayed_attrs and exclude_proj != normalize_exclude_proj(saved_cp["exclude_proj"]):
            raise CliUsageError("--exclude-proj cannot override --plan. Omit the flag to replay saved exclusions.")


def pv_reserved_paths(out_dir: Path) -> list[tuple[str, Path]]:
    parent, name = out_dir.parent, out_dir.name
    return [
        ("--pv-output", parent / f".utq-pv-cand.{name}"),
        ("--pv-staging", parent / f".utq-pre-pv.{name}"),
        ("--pv-backup", parent / f"{name}.pre-pv"),
        ("--pv-rejected", parent / f"{name}.pv-rejected"),
    ]


def _read_contained_manifest(cache_dir: Path) -> dict[str, Any] | None:
    try:
        cache_res_name = cache_dir.resolve().name
    except (OSError, RuntimeError, ValueError):
        cache_res_name = cache_dir.name
    allowed = tuple(dict.fromkeys(n for n in (cache_dir.name, cache_res_name) if n))
    try:
        mpath = assert_contained_file(
            cache_dir, "teacher_cache_manifest.json", "utq convert", allowed_snapshot_subdirs=allowed
        )
    except ValueError as exc:
        raise CliUsageError(f"--eval-teacher-cache manifest path rejected: {exc}") from exc
    if mpath is None:
        return None
    try:
        obj = json.loads(mpath.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CliUsageError(f"--eval-teacher-cache manifest is unreadable ({mpath}): {exc}") from exc
    if not isinstance(obj, dict):
        raise CliUsageError(f"--eval-teacher-cache manifest must be a JSON object: {mpath}")
    return obj


def _validate_existing_cache(cache: Path, opts: dict[str, Any], model_dir: Path | None) -> None:
    from ..eval.teacher_cache import _resolve_track_cache_dir, validate_teacher_cache_manifest

    track_inputs: list[tuple[str, Path | None]] = []
    if opts.get("wikitext_path") is not None:
        track_inputs.append(("wikitext2", opts["wikitext_path"]))
    if opts.get("panel_path") is not None:
        track_inputs.append(("panel", opts["panel_path"]))
    if not track_inputs and cache.is_dir():
        root_obj = _read_contained_manifest(cache)
        if root_obj is not None:
            track_inputs.append((str(root_obj.get("track") or "default"), None))
        else:
            for sub_dir in sorted(cache.iterdir()):
                if not sub_dir.is_dir():
                    continue
                sub_obj = _read_contained_manifest(sub_dir)
                if sub_obj is not None:
                    t_label = str(sub_obj.get("track") or sub_dir.name)
                    if t_label != sub_dir.name:
                        raise CliUsageError(
                            f"--eval-teacher-cache directory {sub_dir.name!r} contains mismatched track {t_label!r}."
                        )
                    track_inputs.append((t_label, None))
    if not track_inputs:
        raise CliUsageError("--eval-teacher-cache alone requires an existing teacher cache manifest")

    for tname, ppath in track_inputs:
        try:
            cdir = _resolve_track_cache_dir(cache, tname)
        except (OSError, ValueError) as exc:
            raise CliUsageError(f"Invalid --eval-teacher-cache ({cache}): {exc}") from exc
        m_obj = _read_contained_manifest(cdir)
        if m_obj is None:
            if ppath is not None:
                continue
            raise CliUsageError(f"--eval-teacher-cache missing manifest for track {tname!r}: {cdir}")
        try:
            validate_teacher_cache_manifest(
                m_obj,
                expected_track=tname, require_floor=True,
                panel_path=ppath,
                teacher_spec=str(model_dir) if model_dir is not None else None,
                max_len=4096 if tname != "wikitext2" else None,
                wikitext_n_ctx=512 if tname == "wikitext2" else None,
                max_docs=opts.get("max_docs"),
                enable_thinking=None,
                add_bos=None,
                fp32_lm_head=True,
            )
        except ValueError as exc:
            msg = f"Invalid --eval-teacher-cache ({cdir / 'teacher_cache_manifest.json'}): {exc}"
            raise CliUsageError(msg) from exc


def validate_eval_options(
    args: argparse.Namespace,
    writable: list,
    readonly: list,
    *,
    model_dir: Path | None = None,
    pkg_mode: str = "complete",
) -> dict | None:
    """Include caches and reports in the same overlap checks as the checkpoint."""
    if not getattr(args, "eval", False):
        for key, value in vars(args).items():
            if key.startswith("eval_") and value is not None:
                raise CliUsageError(f"--{key.replace('_', '-')} requires --eval")
        return None
    if pkg_mode != "complete":
        raise CliUsageError(
            "--eval requires --packaging-mode complete (overlay checkpoints omit base weights)."
        )
    if not (args.eval_wikitext or args.eval_panel or args.eval_teacher_cache):
        raise CliUsageError("--eval requires --eval-wikitext, --eval-panel or --eval-teacher-cache")
    if args.eval_max_docs is not None and args.eval_max_docs <= 0:
        raise CliUsageError("--eval-max-docs must be > 0")
    opts: dict[str, Any] = {"max_docs": args.eval_max_docs}
    for name in ("wikitext", "panel"):
        raw = getattr(args, "eval_" + name)
        if raw is not None:
            flag = "--eval-" + name
            path = validate_corpus_file(raw, flag)
            readonly.append((flag, path))
            opts[name + "_path"] = path
    if args.eval_teacher_cache is not None:
        cache = Path(args.eval_teacher_cache).expanduser()
        if not args.eval_teacher_cache.strip() or (cache.exists() and not cache.is_dir()):
            raise CliUsageError("--eval-teacher-cache must name a directory")
        has_manifest = (cache / "teacher_cache_manifest.json").is_file() or any(
            cache.glob("*/teacher_cache_manifest.json")
        )
        if not (args.eval_wikitext or args.eval_panel) and not has_manifest:
            raise CliUsageError("--eval-teacher-cache alone requires an existing teacher cache manifest")
        if cache.is_dir():
            _validate_existing_cache(cache, opts, model_dir)
        writable.append(("--eval-teacher-cache", cache))
        opts["teacher_cache_dir"] = cache
    if args.eval_output_json is not None:
        report = Path(args.eval_output_json).expanduser()
        if not args.eval_output_json.strip() or report.is_dir():
            raise CliUsageError("--eval-output-json must name a regular file outside the checkpoint")
        try:
            _check_raw_dotdot_symlinks(report, "--eval-output-json")
            _walk_check_no_symlinks(report.absolute(), "--eval-output-json")
        except ValueError as exc:
            raise CliUsageError(str(exc)) from exc
        writable.append(("--eval-output-json", report))
    return opts


def _host_ram_gib() -> float | None:
    if sys.platform != "darwin":
        return linux_host_ram_gib()[0]
    try:
        return int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], timeout=5)) / GIB
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def _source_gib(model: Path) -> float:
    """Count indexed shards once, including subdirectories, and ignore unrelated artifacts."""
    for name in ("model.safetensors.index.json", "consolidated.safetensors.index.json"):
        index = assert_contained_file(model, name, "utq convert")
        if index is not None:
            data = json.loads(index.read_text(encoding="utf-8"))
            names = set((data.get("weight_map") or {}).values())
            if names:
                shards = [require_safe_rel_path(model, rel, "utq convert") for rel in names]
                if all(p.is_file() for p in shards):
                    return sum(p.stat().st_size for p in shards) / GIB
            if (data.get("metadata") or {}).get("total_size"):
                return int(data["metadata"]["total_size"]) / GIB
    files = select_unindexed_safetensors(model)
    if files:
        return sum(require_safe_rel_path(model, name, "utq convert").stat().st_size for name in files) / GIB
    return sum(p.stat().st_size for p in model.glob("pytorch_model*.bin") if p.is_file()) / GIB


def _safetensors_bytes(root: Path | None) -> float:
    if root is None or not root.is_dir():
        return 0.0
    total = 0
    for p in root.rglob("*.safetensors"):
        try:
            rel = str(p.relative_to(root))
            contained = assert_contained_file(root, rel, "utq convert")
            if contained is not None and contained.is_file():
                total += contained.stat().st_size
        except (OSError, ValueError):
            continue
    return total / GIB


def _total_layer_count(ctx: dict) -> int | None:
    cfg_p = assert_contained_file(Path(ctx["model_dir"]), "config.json", "utq convert")
    if cfg_p is None:
        return None
    try:
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
        val = tc.get("num_hidden_layers") if isinstance(tc, dict) else None
        return int(val) if isinstance(val, int) and val > 0 else None
    except (OSError, ValueError, TypeError):
        return None


_PLE_KEY_TOKENS = ("ple_embedding", "embed_tokens_per_layer", "per_layer")
_RANGE_SEG_RX = re.compile(r"^(\d+)(?:-(\d+))?:(\d+(?:\.\d+)?)$")


def _source_dtype_and_ple(model: Path) -> tuple[int, bool, bool]:
    """Read config and safetensors headers only to infer source width and PLE presence."""
    cfg: dict[str, Any] = {}
    cfg_p = assert_contained_file(model, "config.json", "utq convert")
    if cfg_p is not None:
        try:
            loaded = json.loads(cfg_p.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                cfg = loaded
        except (OSError, ValueError):
            pass
    tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    has_ple = bool(tc.get("ple_layer_ids") or tc.get("per_layer_input_size"))

    shards: list[Path] = []
    for name in ("model.safetensors.index.json", "consolidated.safetensors.index.json"):
        idx_p = assert_contained_file(model, name, "utq convert")
        if idx_p is None:
            continue
        try:
            index = json.loads(idx_p.read_text(encoding="utf-8"))
            if not isinstance(index, dict) or not isinstance(index.get("weight_map"), dict):
                continue
            wmap = index["weight_map"]
        except (OSError, ValueError):
            continue
        if any(any(tok in str(k) for tok in _PLE_KEY_TOKENS) for k in wmap):
            has_ple = True
        for rel in sorted(set(str(v) for v in wmap.values())):
            try:
                sp = require_safe_rel_path(model, rel, "utq convert")
                if sp.is_file():
                    shards.append(sp)
            except ValueError:
                continue
        break
    if not shards:
        for rel in select_unindexed_safetensors(model):
            try:
                sp = require_safe_rel_path(model, rel, "utq convert")
                if sp.is_file():
                    shards.append(sp)
            except ValueError:
                continue

    dtype_bytes: dict[str, int] = {}
    for sp in shards:
        try:
            hdr = read_safetensors_header(sp)[0]
        except (OSError, ValueError):
            continue
        if not isinstance(hdr, dict):
            continue
        for key, meta in hdr.items():
            if key == "__metadata__" or not isinstance(meta, dict):
                continue
            if not has_ple and any(tok in key for tok in _PLE_KEY_TOKENS):
                has_ple = True
            dt = str(meta.get("dtype") or "")
            offs = meta.get("data_offsets")
            if dt and isinstance(offs, list) and len(offs) == 2:
                try:
                    dtype_bytes[dt] = dtype_bytes.get(dt, 0) + max(0, int(offs[1]) - int(offs[0]))
                except (TypeError, ValueError):
                    pass

    total = sum(dtype_bytes.values())
    if total > 0:
        dtypes = set(dtype_bytes)
        f32_bytes = dtype_bytes.get("F32", 0)
        source_bits = 32 if f32_bytes > total * 0.5 else 16
        is_uniform_16bit = (dtypes <= {"BF16", "F16", "F32"}) and (f32_bytes <= total * 0.05)
        return source_bits, is_uniform_16bit, has_ple

    raw_dt = str(tc.get("torch_dtype") or tc.get("dtype") or "").lower()
    if raw_dt in ("float32", "fp32", "f32"):
        return 32, False, has_ple
    if raw_dt in ("bfloat16", "bf16", "float16", "fp16", "f16"):
        return 16, True, has_ple
    return 16, False, has_ple


def _parse_bpw_spec_rate(raw_spec: Any, tot_layers: int | None) -> tuple[float, bool]:
    text = str(raw_spec).strip()
    if ":" not in text and "," not in text:
        return float(text), False
    parts = [p.strip() for p in text.split(",") if p.strip()]
    parsed: list[tuple[int, int, float]] = []
    for seg in parts:
        m = _RANGE_SEG_RX.match(seg)
        if not m:
            parsed = []
            break
        lo = int(m.group(1))
        hi = int(m.group(2)) if m.group(2) is not None else lo
        parsed.append((lo, hi, float(m.group(3))))
    if parsed and tot_layers and tot_layers > 0:
        layer_rates: dict[int, float] = {}
        for lo, hi, rate in parsed:
            for idx in range(max(0, lo), min(tot_layers, hi + 1)):
                layer_rates[idx] = rate
        if layer_rates:
            return sum(layer_rates.values()) / float(len(layer_rates)), True
    return max(float(seg.split(":")[-1]) for seg in parts), True


def _output_gib(ctx: dict, source: float, source_bits: int = 16) -> tuple[float, bool]:
    plan = ctx.get("plan_obj") or {}
    pkg_mode = ctx.get("pkg_mode", "complete")
    tot_layers = _total_layer_count(ctx)
    has_exact_plan = False
    if pkg_mode == "overlay":
        budget = plan.get("budget_breakdown_bytes") or {}
        if budget.get("quantized_bytes"):
            est = budget["quantized_bytes"] / GIB
            has_exact_plan = True
        else:
            spec = ctx.get("bpw_spec") or plan.get("avg_quant_bpw") or 4
            rate, _ = _parse_bpw_spec_rate(spec, tot_layers)
            est = source * rate / float(source_bits)
    else:
        breakdown = plan.get("byte_breakdown") or {}
        if breakdown.get("complete") and breakdown.get("file_total_bytes"):
            est = breakdown["file_total_bytes"] / GIB
            has_exact_plan = True
        elif any(plan.get(k) for k in ("checkpoint_bytes", "total_bytes", "estimated_total_bytes")):
            val = next(
                plan[k] for k in ("checkpoint_bytes", "total_bytes", "estimated_total_bytes") if plan.get(k)
            )
            est = val / GIB
            has_exact_plan = True
        elif plan.get("checkpoint_gib"):
            est = float(plan["checkpoint_gib"])
            has_exact_plan = True
        else:
            budget = plan.get("budget_breakdown_bytes") or {}
            if budget.get("total_resident_bytes"):
                est = (budget["total_resident_bytes"] - budget.get("kv_reserve_bytes", 0)
                       + budget.get("offloaded_bytes", 0)) / GIB - (plan.get("fixed_overhead_gib") or 0)
                has_exact_plan = True
            else:
                spec = ctx.get("bpw_spec") or plan.get("avg_quant_bpw") or 4
                rate, _ = _parse_bpw_spec_rate(spec, tot_layers)
                est = source * rate / float(source_bits)
    layers = ctx.get("layers")
    if layers is not None and tot_layers and tot_layers > 0:
        frac = min(1.0, len(layers) / float(tot_layers))
        est = est * frac if pkg_mode == "overlay" else est * frac + source * (1.0 - frac)
    return est, has_exact_plan


def _hessian_space_gib(ctx: dict, source: float) -> tuple[float, float]:
    """Estimate pack growth and peak additional space while replacing one layer at a time."""
    if ctx.get("route") != "two_step" or ctx.get("hessian_dir") is not None:
        return 0.0, 0.0
    layers = ctx.get("hessian_layer_bytes")
    if layers is None:
        return source, source  # No geometry available for an unindexed source.
    directory = ctx.get("save_h_dir")
    growth = peak = 0
    for lid, size in sorted(layers.items()):
        peak = max(peak, growth + size)  # The old file remains until the atomic replacement.
        growth += size
        if directory is not None:
            path = directory / f"layer_{lid:03d}.pt"
            _walk_check_no_symlinks(path.absolute(), "utq convert(--save-hessians-dir)")
            if path.is_file():
                stat = path.stat()
                if stat.st_nlink == 1:
                    growth -= min(size, stat.st_size)
    return growth / GIB, peak / GIB


def _detect_cuda_vram_gib(ctx: dict) -> float | None:
    if sys.platform != "linux":
        return None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            timeout=3,
            text=True,
        ).strip().splitlines()
        gpus = ctx.get("gpus") or [0]
        vals = [float(line.strip()) / 1024.0 for line in out if line.strip()]
        picked = [vals[i] for i in gpus if 0 <= i < len(vals)]
        return min(picked) if picked else (vals[0] if vals else None)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def compute_convert_preflight(ctx: dict[str, Any], out_dir: Path, *, args=None) -> dict[str, Any]:
    """Estimate disk and memory consumption before creating output or loading the encoder."""
    model = Path(ctx["model_dir"])
    source = _source_gib(model)
    source_bits, is_uniform_16bit, has_ple_shards = _source_dtype_and_ple(model)
    output, has_exact_plan = _output_gib(ctx, source, source_bits=source_bits)
    temp, capture_peak = _hessian_space_gib(ctx, source)
    output_volume = _deepest_existing_ancestor(out_dir.resolve())[0]
    model_volume = _deepest_existing_ancestor(model.resolve())[0]
    ple_dir = ctx.get("ple_dir")
    ple_volume = _deepest_existing_ancestor(Path(ple_dir).resolve())[0] if ple_dir is not None else None
    same_mount_ple = (
        (has_ple_shards and model_volume.stat().st_dev == output_volume.stat().st_dev)
        or (ple_volume is not None and ple_volume.stat().st_dev == output_volume.stat().st_dev)
    )
    free = shutil.disk_usage(output_volume).free / GIB
    ram = _host_ram_gib()
    resume = bool(ctx.get("resume", True))
    existing_files_gib = _safetensors_bytes(out_dir)
    existing_out_gib = existing_files_gib if resume else 0.0
    no_resume_overwrite = (not resume) and existing_files_gib > 0.0
    pool_dir = ctx.get("shard_pool")
    pool_reusable_gib = 0.0
    if resume and pool_dir is not None and Path(pool_dir).is_dir():
        pool_vol = _deepest_existing_ancestor(Path(pool_dir).resolve())[0]
        if pool_vol.stat().st_dev == output_volume.stat().st_dev:
            from .convert_pool import reusable_bytes
            pool_reusable_gib = reusable_bytes(ctx, args) / GIB
    raw_spec = str(ctx.get("bpw_spec") or "")
    is_layer_map = (":" in raw_spec or "," in raw_spec)
    hard_check_reliable = (
        ctx.get("pkg_mode", "complete") == "complete"
        and ctx.get("layers") is None
        and ctx.get("ple_quant", "none") == "none"
        and ctx.get("pt_quant", "none") == "none"
        and ctx.get("mtp_quant", "none") == "none"
        and (has_exact_plan or not any(ctx.get(k) for k in ("embed_bpw", "lm_head_bpw", "dense_bpw", "exclude_proj")))
        and not ctx.get("vision")  # Decoder plans do not account for visual precision changes.
        and not ctx.get("exclude_prefix")
        and not no_resume_overwrite
        and not same_mount_ple
        and (has_exact_plan or (is_uniform_16bit and not is_layer_map))
    )
    remaining_gib = max(0.0, output - existing_out_gib - pool_reusable_gib)
    from .cmd_publish import scan_source_metadata_for_publish

    warnings = scan_source_metadata_for_publish(model)
    disk_error = output_space_error(remaining_gib, free) if hard_check_reliable else None
    if disk_error:
        warnings.append(disk_error)
    elif free < remaining_gib * 1.05:
        warnings.append(
            f"Estimated remaining output ({remaining_gib * 1.05:.2f} GiB incl. margin) may exceed "
            f"free space ({free:.2f} GiB); advisory only."
        )
    if ctx.get("pv_corpus") is not None:
        pv_need = max(output * 2.05 - existing_out_gib, 0.0)
        if free < pv_need:
            warnings.append(
                f"PV-Tuning keeps a second checkpoint copy and may need ~{pv_need:.2f} GiB free ({free:.2f} GiB free)."
            )
    if capture_peak:
        scratch = (ctx.get("save_h_dir") or out_dir.parent).resolve()
        ancestor = _deepest_existing_ancestor(scratch)[0]
        same_volume = ancestor.stat().st_dev == output_volume.stat().st_dev
        available = free if same_volume else shutil.disk_usage(ancestor).free / GIB
        need = max(capture_peak, temp + remaining_gib) if same_volume else capture_peak
        if available < need * 1.05:
            warnings.append(f"Capture and conversion may need {need:.2f} GiB of additional disk space on {ancestor}.")
    if ram is not None and ram < source * 1.1:
        warnings.append(f"Host RAM ({ram:.2f} GiB) may be tight for {source:.2f} GiB of source weights.")
    if ctx.get("eval_options") is not None:
        vram = _detect_cuda_vram_gib(ctx)
        if vram is not None and vram < source * 1.1:
            warnings.append(
                f"GPU VRAM ({vram:.1f} GiB) may be tight for the BF16 teacher ({source:.1f} GiB) during --eval."
            )
    return {
        "source_gib": source,
        "est_output_gib": output,
        "existing_output_gib": existing_out_gib,
        "pool_reusable_gib": pool_reusable_gib,
        "remaining_output_gib": remaining_gib,
        "hard_check_reliable": hard_check_reliable,
        "disk_error": disk_error,
        "temp_hessian_gib": temp, "capture_peak_gib": capture_peak,
        "free_disk_gib": free,
        "host_ram_gib": ram,
        "warnings": warnings,
    }


def output_space_error(output: float, free: float) -> str | None:
    required = output * 1.05
    if free < required:
        return f"Insufficient disk space. Need {required:.3f} GiB, have {free:.3f} GiB."
    return None


def render_preflight(info: dict) -> str:
    ram = info["host_ram_gib"]
    ram_text = f"{ram:.2f} GiB" if ram is not None else "unknown"
    return (f"  Preflight:  {info['source_gib']:.2f} GiB source, ~{info['est_output_gib']:.2f} GiB output, "
            f"~{info['temp_hessian_gib']:.2f} GiB Hessians, {info['free_disk_gib']:.2f} GiB free, {ram_text} RAM"
            + "".join(f"\n  Warning:    {w}" for w in info["warnings"]))


def _run_evaluation_core(args: argparse.Namespace, ctx: dict, final_dir: str) -> tuple[dict | None, str | None]:
    from ..eval.harness import evaluate_utq_checkpoint

    options = ctx["eval_options"]
    dest = Path(args.eval_output_json).expanduser() if args.eval_output_json else None
    for path in (dest, options.get("teacher_cache_dir")):
        if path is not None and _paths_overlap(path, Path(final_dir)):
            raise CliUsageError("Keep evaluation files outside the verified checkpoint directory.")
    kind, index = parse_quantize_device(ctx["device_raw"], ctx["gpus"])
    # MPS does not implement FP64 KL. Use the CPU on Metal hosts.
    cpu = kind == "metal" or (kind == "auto" and not ctx["gpus"] and _is_apple_silicon())
    device = "cpu" if cpu else f"cuda:{index if index is not None else (ctx['gpus'] or [0])[0]}"
    report = evaluate_utq_checkpoint(
        model_spec=final_dir, teacher_spec=str(ctx["model_dir"]), device=device,
        trust_remote_code=args.trust_remote_code, **options,
    )
    tracks = {name: {k: data[k] for k in ("summary", "by_domain") if k in data}
              for name, data in report["tracks"].items()}
    if dest is not None:
        try:
            write_json_atomic(dest, report)
        except Exception as exc:
            return {"tracks": tracks, "output_json": None}, f"{type(exc).__name__}: {exc}"
    return {"tracks": tracks, "output_json": str(dest) if dest else None}, None


def run_evaluation_safe(args: argparse.Namespace, ctx: dict, final_dir: str) -> tuple[dict | None, str | None]:
    try:
        return _run_evaluation_core(args, ctx, final_dir)
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def emit_eval_summary_lines(evaluation: dict | None, eval_error: str | None, pv_res: dict | None,
                            final_dir: str) -> tuple[list[str], str | None]:
    lines: list[str] = []
    if pv_res is not None:
        if pv_res.get("promoted") != "pre_pv":
            lines.append(f"PV-Tuned -> {final_dir}")
        else:
            lines.append(f"PV-Tuning rejected by gate -> retained baseline at {final_dir} "
                         f"(candidate: {pv_res.get('preserved_path')})")
    if evaluation is not None:
        lines.append(render_evaluation(evaluation))
    err_line = f"[utq convert] evaluation failed after verified checkpoint: {eval_error}" if eval_error else None
    return lines, err_line


def render_evaluation(result: dict) -> str:
    parts = []
    for name, track in result["tracks"].items():
        summary = track["summary"]
        parts.append(f"{name} KL {summary['mean_kl']:.6f}, Top-1 {summary['top1_pct']:.2f}%, "
                     f"confident flips {summary['confident_flips']}")
    return "Evaluation: " + " / ".join(parts)
