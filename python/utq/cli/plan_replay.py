# SPDX-License-Identifier: Apache-2.0
"""Plan v2 serialization, exact byte breakdown, public sanitization, and CLI replay helpers (stdlib-only)."""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import math
import pathlib
import re
from collections.abc import Mapping, Sequence
from typing import Any

from .._cli_util import parse_layer_spec
from .._core.geometry import GIB
from .._core.model_specs import LAYER_PREFIX_PATTERNS
from .._core.paths import assert_contained_file, read_safetensors_header, validate_safe_rel_path, write_json_atomic
from ..allocate import bpw_to_bpw_x2
from ..pack import default_codebook_for_bpw_x2
from ..pack.ple_fp8 import is_ple_ngram_tensor_key
from .common import _resolve_preset

PLAN_SCHEMA_VERSION, PLAN_FORMAT_V2 = "utq.plan.v1", "utq.plan.v2"
_LAYER_PATS = (*(p for _, p in LAYER_PREFIX_PATTERNS), re.compile(r"^transformer\.h\.(\d+)\."), re.compile(r"^gpt_neox\.layers\.(\d+)\."))
_SKIP_SEGS = frozenset({"router", "gate", "shared_expert_gate", "norm", "layernorm", "layer_norm", "rmsnorm", "rms_norm", "ln_1", "ln_2", "ln_f"})
_NORM_SUFFIXES = ("_norm", "layernorm", "layer_norm", "rmsnorm", "rms_norm")
_SECRET_SUBS = ("secret", "api_key", "apikey", "password", "passwd", "private_key", "access_key", "bearer")
_KEY_SPLIT_RX = re.compile(r"[^a-z0-9]+")
_PRIV_HOME_RX = re.compile(
    r"(?<!\w)/(?:Users|home|srv|mnt|root|workspace|data|tmp|var|opt|private|Volumes|scratch|media|etc|usr)/[^\s'\",;)\]}]+", re.IGNORECASE,
)
_PRIVATE_IP_RX = re.compile(
    r"\b(?:10\.\d{1,3}|172\.(?:1[6-9]|2\d|3[0-1])|192\.168|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7]))"
    r"\.\d{1,3}\.\d{1,3}\b|\b127\.0\.0\.1\b|\bf[cd][0-9a-f]{2}:[0-9a-f:]+\b", re.I,
)
_LOCAL_HOST_RX = re.compile(r"\b[A-Za-z0-9][A-Za-z0-9_-]*\.(?:lan|local|internal|ts\.net)\b", re.I)
_UNC_RX = re.compile(r"\\\\[A-Za-z0-9._-]+\\[^\s]+")
_TOKEN_VAL_RX = re.compile(
    r"\b(?:hf_[A-Za-z0-9]{10,}|gh[pos]_[A-Za-z0-9]{16,}|github_pat_[A-Za-z0-9_]{16,}|sk-[A-Za-z0-9_-]{16,}"
    r"|AKIA[0-9A-Z]{16}|xox[baprs]-[A-Za-z0-9-]+|AIza[0-9A-Za-z_-]{35}"
    r"|eyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}|(?i:bearer)\s+[A-Za-z0-9._-]{16,})"
)
_WIN_DRIVE_RX = re.compile(r"(?<!\w)[A-Za-z]:[\\/]")
_USER_PATH_RX = re.compile(r"(?<!\w)~/[\w.-]*\w")

_BUDGET_FIELDS = (
    ("device_memory_gib", ("--device-memory-gib",)), ("target_gib", ("--target-gib",)),
    ("target_bpw", ("--target-bpw",)), ("bpw", ("-b", "--bpw")),
)
_PLANNING_ONLY = frozenset({
    "max_model_len", "tensor_parallel_size", "kv_cache_dtype", "gpu_memory_utilization",
    "reserve_gib", "kv_gib", "fixed_overhead_gib", "min_bpw", "max_bpw", "offload_pattern",
})
_NON_BUDGET_KEYS = (
    "dataset", "chat_template", "mix_weights", "source_format",
    "scope", "max_model_len", "tensor_parallel_size", "kv_cache_dtype", "gpu_memory_utilization",
    "reserve_gib", "kv_gib", "fixed_overhead_gib", "min_bpw", "max_bpw", "offload_pattern",
    "vision_bpw", "exclude_prefix",
    "dense_bpw", "embed_bpw", "lm_head_bpw", "exclude_proj", "codebook_id", "passthrough_quant",
    "aux_sim", "ple_quant", "mtp_quant", "packaging_mode", "preset", "mode", "max_docs",
    "tokens_per_doc", "shuffle_seed", "ldlq_block_size", "viterbi_warmup_steps", "hessian_damping",
    "expert_shrinkage", "pv_tune", "pv_docs", "pv_preset", "pv_discrete_scope", "pv_top_experts",
    "deterministic", "seed", "antithetic_mlp", "capture_lm_head_fisher", "no_lm_head_fisher",
)
_CUSTOM_OPTS = {
    "tokens_per_doc": ("--tokens-per-doc", "--cal-len"),
    "tensor_parallel_size": ("-tp", "--tensor-parallel-size"), "aux_sim": ("--aux-sim", "--no-aux-sim"),
    "packaging_mode": ("--packaging-mode", "--low-disk"),
    "pv_tune": ("--pv-tune", "--no-pv-tune"), "deterministic": ("--deterministic", "--no-deterministic"),
}
_DIRECT_ARG_KEYS = (
    "antithetic_mlp", "shuffle_seed", "capture_lm_head_fisher", "no_lm_head_fisher",
    "max_model_len", "kv_cache_dtype", "aux_sim", "max_docs", "tokens_per_doc",
    "hessian_damping", "expert_shrinkage", "pv_docs", "pv_preset", "pv_discrete_scope", "pv_top_experts", "seed",
)


def plan_inputs(value: str):
    """Select directory or Hub header planning without fetching remote tensor payloads."""
    from .._checkpoint import resolve_checkpoint
    from .._cli_util import CliUsageError
    from ..allocate import read_checkpoint_tensor_headers
    from ..allocate.planner import _read_dir_config_json

    path, identity = resolve_checkpoint(value, metadata_only=True)
    if not path.exists():
        raise CliUsageError(f"model directory does not exist: {path}")
    if not path.is_dir():
        raise CliUsageError(f"model path is not a directory: {path}")
    if not identity:
        return path, path.name, read_checkpoint_tensor_headers(path), _read_dir_config_json(path), identity
    from huggingface_hub import HfApi

    meta = HfApi().get_safetensors_metadata(identity["source_repo_id"], revision=identity["source_revision"])
    headers = {}
    for filename, shard in meta.files_metadata.items():
        for key, tensor in shard.tensors.items():
            if key in headers or meta.weight_map.get(key) != filename:
                raise CliUsageError(f"Conflicting Hub tensor ownership for {key}")
            start, end = tensor.data_offsets
            headers[key] = (tensor.dtype, list(tensor.shape), end - start)
    if headers.keys() != meta.weight_map.keys():
        raise CliUsageError("Hub tensor headers do not cover the source index")
    config = _read_dir_config_json(path)
    return path, identity["model_dir_name"], headers, config, identity


def load_replay(args, argv):
    from .._cli_util import CliUsageError
    from .toml_config import load_plan_file

    if getattr(args, "plan", None) is None:
        return None, []
    path = pathlib.Path(args.plan).expanduser()
    if not path.is_file():
        raise CliUsageError(f"--plan file not found: {path}")
    try:
        plan = load_plan_file(path)
    except (ValueError, OSError) as exc:
        raise CliUsageError(f"Invalid --plan {path}: {exc}") from exc
    return plan, apply_plan_replay_defaults(args, plan, raw_argv=argv, skip_budget_fields=True)


def source_stats(root: pathlib.Path, targets: dict, source_format: str, wave: int) -> dict[str, Any]:
    """Coverage validates scales. The encoder's SafetensorsIndex performs the actual lazy reads."""
    from ..adapters.base import SafetensorsIndex

    rows = [t for group in targets.values() for t in group]
    index = SafetensorsIndex(root)
    native = {"fp8": {"F8_E4M3", "F8_E4M3FN"}, "mxfp4": {"I8", "U8"}}
    dtypes = {index.tensor_meta(k)[0] for t in rows for k in t.source_keys}
    detected = next((fmt for fmt, types in native.items() if types & dtypes), None)
    if source_format != "auto" and not native[source_format].intersection(dtypes):
        raise ValueError(f"No selected {source_format} weights. Check --source-format and --scope.")
    # Gate and up projections share a Gram matrix. Routed experts have one matrix per expert.
    grams = {lid: sum({t.hessian_key: 8 * t.K**2 * (1 if t.shared_hessian else t.E) for t in group}.values())
             for lid, group in targets.items()}
    return {"detected_source_format": detected,
            "target_weights": sum(t.N * t.K * t.E for t in rows), "hessian_layer_bytes": grams,
            "wave_gib": sum(sorted(grams.values(), reverse=True)[:wave]) / GIB}


def validate_source_selection(root, scope, layers, excluded, mode, antithetic, pv, plan, dense_bpw, codebook,
                              *, replay=False, source_format="auto", wave=1):
    from .._cli_util import CliUsageError
    from .._core.target_coverage import has_source, selected_targets
    from ..allocate.discovery import validate_plan_targets

    if not has_source(root):
        if source_format != "auto":
            raise CliUsageError("--source-format requires source weight headers")
        if replay:
            raise CliUsageError("Replay requires source weight headers. Regenerate the plan from the checkpoint.")
        return None, {}
    try:
        targets = selected_targets(root, scope, layers, excluded, mode=mode, antithetic_mlp=antithetic, pv=pv)
        validate_plan_targets(plan, targets, dense_bpw=dense_bpw, codebook=codebook)
        prefixes = {lid: [t.prefix for t in rows] for lid, rows in targets.items()}
        return prefixes, source_stats(root, targets, source_format, wave)
    except (ValueError, RuntimeError, OSError, KeyError, TypeError, AttributeError) as exc:
        raise CliUsageError(f"Source coverage check failed: {exc}") from exc


def _mask_abs_path(raw: str) -> str:
    base = pathlib.PurePosixPath(raw.replace("\\", "/").rstrip("/")).name
    return f"<local-path>/{base}" if base else "<local-path>"


def contains_private_text(text: str) -> bool:
    """Match explicit private paths and identifiers without treating slash tokens as paths."""
    return bool(
        _PRIV_HOME_RX.search(text) or _WIN_DRIVE_RX.search(text) or _USER_PATH_RX.search(text)
        or _UNC_RX.search(text) or _LOCAL_HOST_RX.search(text) or _PRIVATE_IP_RX.search(text) or _TOKEN_VAL_RX.search(text)
    )


def _sanitize_str(text: str) -> str:
    s = _TOKEN_VAL_RX.sub("<redacted-token>", _UNC_RX.sub("<local-path>", text))
    if (s.startswith("/") and len(s) > 1 and not s.startswith("//")) or s.startswith("~/") or _WIN_DRIVE_RX.match(s):
        return _mask_abs_path(s)
    s = _PRIV_HOME_RX.sub(lambda m: _mask_abs_path(m.group(0)), s)
    return _LOCAL_HOST_RX.sub("<private-host>", _PRIVATE_IP_RX.sub("<private-ip>", s))


def sanitize_public_value(val: Any) -> Any:
    """Recursively scrub private local paths, RFC1918 IPs, local hostnames, and secret keys/tokens."""
    if val is None or isinstance(val, (bool, int)):
        return val
    if isinstance(val, float):
        return val if math.isfinite(val) else None
    if isinstance(val, (pathlib.PurePath, str)):
        return _sanitize_str(str(val))
    if isinstance(val, Mapping):
        return {
            str(k): sanitize_public_value(v)
            for k, v in val.items()
            if not (any(tok in (low := str(k).strip().lower()) for tok in _SECRET_SUBS) or "token" in [p for p in _KEY_SPLIT_RX.split(low) if p])
        }
    if isinstance(val, (list, tuple)):
        return [sanitize_public_value(v) for v in val]
    return _sanitize_str(str(val))


def _is_decoder_layer_tensor(key: str) -> bool:
    if is_ple_ngram_tensor_key(key):
        return False
    suffix = next((key[m.end():] for pat in _LAYER_PATS if (m := pat.match(key)) is not None), "")
    return bool(suffix) and not any(
        seg in _SKIP_SEGS or seg.endswith(_NORM_SUFFIXES) for seg in (p.lower() for p in suffix.split(".") if p)
    )


def _breakdown_dict(
    dec_b: int, non_ple_b: int, ple_b: int, file_b: int, n_tensors: int, n_shards: int,
    *, complete: bool, missing: list[str], reason: str | None = None,
) -> dict[str, Any]:
    tot_b = non_ple_b + ple_b
    out: dict[str, Any] = {
        "decoder_bytes": dec_b, "non_ple_bytes": non_ple_b, "ple_bytes": ple_b, "total_bytes": tot_b, "file_total_bytes": file_b,
        "decoder_gib": round(dec_b / GIB, 3), "non_ple_gib": round(non_ple_b / GIB, 3), "ple_gib": round(ple_b / GIB, 3),
        "total_gib": round(tot_b / GIB, 3), "file_total_gib": round(file_b / GIB, 3), "tensor_count": n_tensors,
        "shard_count": n_shards, "complete": complete, "partial": not complete, "missing_shards": sorted(missing),
    }
    if reason is not None:
        out["reason"] = reason
    return out


def _read_json_opt(path: pathlib.Path) -> dict[str, Any] | None:
    try:
        parsed = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
        return parsed if isinstance(parsed, dict) else None
    except (OSError, ValueError):
        return None


def compute_checkpoint_byte_breakdown(ckpt_dir: pathlib.Path | str) -> dict[str, Any]:
    """Compute exact `decoder`/`non_ple`/`ple`/`total` byte totals from safetensors headers only."""
    cdir = pathlib.Path(ckpt_dir)
    if not cdir.is_dir():
        return _breakdown_dict(0, 0, 0, 0, 0, 0, complete=False, missing=[], reason="directory_not_found")
    shard_names: list[str] = []
    missing: list[str] = []
    partial = False
    try:
        idx_p = assert_contained_file(cdir, "model.safetensors.index.json", "compute_checkpoint_byte_breakdown")
    except ValueError:
        idx_p, partial = None, True
    if idx_p is not None:
        if isinstance(wmap := (_read_json_opt(idx_p) or {}).get("weight_map"), dict) and wmap:
            shard_names = sorted({str(v) for v in wmap.values()})
        else:
            partial = True
    if not (shard_names := shard_names or sorted(p.name for p in cdir.glob("*.safetensors"))):
        return _breakdown_dict(0, 0, 0, 0, 0, 0, complete=False, missing=[], reason="no_shards_found")
    dec_b = non_ple_b = ple_b = file_b = shard_cnt = 0
    seen: set[str] = set()
    for sname in shard_names:
        errs: list[str] = []
        sp = validate_safe_rel_path(cdir, sname, "compute_checkpoint_byte_breakdown", errs)
        try:
            if sp is None or errs or not sp.is_file():
                raise ValueError("missing")
            hdr, _, fsize = read_safetensors_header(sp)
        except (OSError, ValueError):
            missing.append(sname)
            partial = True
            continue
        shard_cnt, file_b = shard_cnt + 1, file_b + int(fsize)
        for tname, tinfo in hdr.items():
            if tname == "__metadata__" or tname in seen or not isinstance(tinfo, dict):
                continue
            offs = tinfo.get("data_offsets")
            if not isinstance(offs, list) or len(offs) != 2 or (nb := int(offs[1]) - int(offs[0])) < 0:
                continue
            seen.add(tname)
            if is_ple_ngram_tensor_key(tname):
                ple_b += nb
            else:
                non_ple_b += nb
                dec_b += nb if _is_decoder_layer_tensor(tname) else 0
    return _breakdown_dict(
        dec_b, non_ple_b, ple_b, file_b, len(seen), shard_cnt,
        complete=(not partial) and (not missing) and shard_cnt > 0, missing=missing,
    )


def _arg_get(args: argparse.Namespace | Mapping[str, Any] | None, key: str, default: Any = None) -> Any:
    return default if args is None else (args.get(key, default) if isinstance(args, Mapping) else getattr(args, key, default))


def _synthesize_layers_map(
    *, finalize_res: Mapping[str, Any] | None, utq_cfg: Mapping[str, Any] | None,
    ctx: Mapping[str, Any] | None, cb_override: int | None,
) -> dict[str, dict[str, Any]]:
    layers: dict[str, dict[str, Any]] = {}
    cfg_l = utq_cfg.get("layers") if isinstance(utq_cfg, Mapping) else None
    fin_l = finalize_res.get("layers") if isinstance(finalize_res, Mapping) else None
    src = fin_l if isinstance(fin_l, Mapping) and fin_l else (cfg_l if isinstance(cfg_l, Mapping) else {})
    for k, rec in sorted(src.items(), key=lambda it: (0, int(it[0])) if str(it[0]).isdigit() else (1, str(it[0]))):
        ks = str(k)
        if not ks.isdigit() or not isinstance(rec, Mapping):
            continue
        cfg_rec = cfg_l.get(ks) if isinstance(cfg_l, Mapping) else None
        rx2_raw = rec.get("bpw_x2")
        if rx2_raw is None and isinstance(rec.get("bpw_x2_set"), Sequence) and rec["bpw_x2_set"]:
            rx2_raw = min(int(x) for x in rec["bpw_x2_set"])
        if rx2_raw is None and isinstance(cfg_rec, Mapping):
            rx2_raw = cfg_rec.get("bpw_x2")
        if rx2_raw is None:
            continue
        rx2 = int(rx2_raw)
        cid_raw = rec.get("codebook_id")
        if cid_raw is None and isinstance(rec.get("codebook_id_set"), Sequence) and rec["codebook_id_set"]:
            cid_raw = rec["codebook_id_set"][0]
        cid = int(cid_raw) if cid_raw is not None else (int(cb_override) if cb_override is not None else default_codebook_for_bpw_x2(rx2))
        entry: dict[str, Any] = {"bpw_x2": rx2, "bpw": round(0.5 * rx2, 1), "codebook_id": cid}
        if isinstance(rec.get("file_bytes"), int):
            entry["bytes"] = int(rec["file_bytes"])
        evidence = cfg_rec if isinstance(cfg_rec, Mapping) and "projection_bpw_x2" in cfg_rec else rec
        proj_r, proj_c = evidence.get("projection_bpw_x2"), evidence.get("projection_codebooks")
        if isinstance(proj_r, Mapping) and proj_r:
            entry["projections"] = {
                str(p): {"bpw_x2": int(r), "bpw": round(0.5 * int(r), 1), "codebook_id": int(proj_c[p]) if isinstance(proj_c, Mapping) and p in proj_c else default_codebook_for_bpw_x2(int(r))}
                for p, r in sorted(proj_r.items())
            }
            entry["mixed_projections"] = len({int(v["bpw_x2"]) for v in entry["projections"].values()}) > 1
        layers[ks] = entry

    if layers or not (bpw_spec := str(ctx.get("bpw_spec") or "").strip() if isinstance(ctx, Mapping) else ""):
        return layers
    for seg in ([s.strip() for s in bpw_spec.split(",") if ":" in s] if ":" in bpw_spec else [f"__u__:{bpw_spec}"]):
        rng, rate_s = seg.split(":", 1)
        rx2 = bpw_to_bpw_x2(rate_s.strip())
        cid = int(cb_override) if cb_override is not None else default_codebook_for_bpw_x2(rx2)
        lids = ((list(ctx.get("layers") or []) if isinstance(ctx, Mapping) else []) or [0]) if rng == "__u__" else (parse_layer_spec(rng.strip(), "--bpw") or ())
        for lid in lids:
            layers[str(int(lid))] = {"bpw_x2": rx2, "bpw": round(0.5 * rx2, 1), "codebook_id": cid}
    return layers


def _resolve_pv_corpus_sha(odir: pathlib.Path, pv_res: Mapping[str, Any] | None, ctx: Mapping[str, Any] | None) -> str | None:
    if isinstance(pv_res, Mapping) and (hit := pv_res.get("corpus_sha256") or (pv_res.get("provenance") or {}).get("corpus_sha256")):
        return str(hit)
    for cand_dir in (odir, odir.with_name(f"{odir.name}-pv")):
        if isinstance(mf := _read_json_opt(cand_dir / "pv_tuning_manifest.json"), Mapping) and mf.get("corpus_sha256"):
            return str(mf["corpus_sha256"])
    try:
        if isinstance(ctx, Mapping) and ctx.get("pv_corpus") and (p := pathlib.Path(ctx["pv_corpus"])).is_file():
            return hashlib.sha256(p.read_bytes()).hexdigest()
    except OSError:
        return None
    return None


def build_resolved_convert_plan(
    *, base_plan: Mapping[str, Any] | None, args: argparse.Namespace | Mapping[str, Any] | None,
    ctx: Mapping[str, Any] | None, finalize_res: Mapping[str, Any] | None,
    out_dir: pathlib.Path | str, pv_res: Mapping[str, Any] | None = None, utq_version: str | None = None,
) -> dict[str, Any]:
    """Assemble a backward-compatible `utq.plan.v1`/`utq.plan.v2` manifest with full replay metadata."""
    from .. import __version__ as _utq_pkg_version

    eff_version = str(_utq_pkg_version if utq_version is None else utq_version)
    odir, utq_cfg = pathlib.Path(out_dir), _read_json_opt(pathlib.Path(out_dir) / "utq_config.json")
    plan: dict[str, Any] = copy.deepcopy(dict(base_plan)) if isinstance(base_plan, Mapping) else {}
    cb_ov = _arg_get(args, "codebook_id")
    if not isinstance(plan.get("layers"), dict) or not plan["layers"]:
        plan["layers"] = _synthesize_layers_map(finalize_res=finalize_res, utq_cfg=utq_cfg, ctx=ctx, cb_override=cb_ov) or {
            "0": {"bpw_x2": 6, "bpw": 3.0, "codebook_id": default_codebook_for_bpw_x2(6)}
        }

    ctx_m: Mapping[str, Any] = ctx if isinstance(ctx, Mapping) else {}
    m_val, preset = ctx_m.get("model_dir"), str(_arg_get(args, "preset", "balanced") or "balanced")
    mname = str(plan.get("model_dir_name") or "").strip() or (pathlib.Path(m_val).name if m_val else "") or str((finalize_res or {}).get("model_dir") or "").strip()
    identity = ctx_m.get("source_identity") or {}
    if identity:
        plan.update(identity)
        mname = identity["model_dir_name"]
    ldlq_ov, warm_ov = _arg_get(args, "ldlq_block_size"), _arg_get(args, "viterbi_warmup_steps")
    resolved_ldl, _ = _resolve_preset(preset if preset in ("fast", "balanced", "quality", "max") else "balanced", ldlq_ov, warm_ov)
    pv_sha = _resolve_pv_corpus_sha(odir, pv_res, ctx_m)
    excl_raw = ctx_m.get("exclude_proj") or _arg_get(args, "exclude_proj")
    excl_val = (",".join(sorted(str(x) for x in excl_raw if str(x).strip())) or None) if isinstance(excl_raw, (list, tuple, set)) else (str(excl_raw).strip() or None if excl_raw is not None else None)
    enc_meta = utq_cfg.get("encoder_metadata") if isinstance(utq_cfg, Mapping) else None
    enc_tag = (enc_meta.get("encoder_tag") if isinstance(enc_meta, Mapping) else None) or (finalize_res or {}).get("encoder_tag") or ctx_m.get("encoder_tag")
    model_rev = _arg_get(args, "base_revision") or (utq_cfg or {}).get("base_revision") or (finalize_res or {}).get("base_revision")

    model_rev = plan.get("source_revision") or model_rev
    eff_scope = str(ctx_m.get("scope") or _arg_get(args, "scope", "auto") or "auto")
    eff_bpw, eff_dev = ctx_m.get("bpw_spec") or _arg_get(args, "bpw"), _arg_get(args, "device_memory_gib")
    eff_tb, eff_tg = _arg_get(args, "target_bpw"), _arg_get(args, "target_gib")
    if eff_bpw is None and eff_dev is None and eff_tg is None and eff_tb is None:
        eff_tb, eff_tg = plan.get("target_bpw"), plan.get("target_gib")

    dataset_eff = ctx_m.get("dataset_eff")
    cparams: dict[str, Any] = {
        "dataset": dataset_eff,
        "chat_template": ctx_m.get("chat_template") if dataset_eff else None,
        "mix_weights": _arg_get(args, "mix_weights") if dataset_eff else None,
        "source_format": ctx_m.get("source_format") or _arg_get(args, "source_format"),
        "scope": eff_scope, "bpw": eff_bpw, "target_gib": eff_tg, "target_bpw": eff_tb, "device_memory_gib": eff_dev,
        "min_bpw": _arg_get(args, "min_bpw", plan.get("min_bpw")), "max_bpw": _arg_get(args, "max_bpw", plan.get("max_bpw")),
        "dense_bpw": ctx_m.get("dense_bpw") or _arg_get(args, "dense_bpw"), "embed_bpw": ctx_m.get("embed_bpw") or _arg_get(args, "embed_bpw"),
        "lm_head_bpw": ctx_m.get("lm_head_bpw") or _arg_get(args, "lm_head_bpw"), "exclude_proj": excl_val, "codebook_id": cb_ov,
        "passthrough_quant": str(ctx_m.get("pt_quant") or _arg_get(args, "passthrough_quant", "none")),
        "ple_quant": str(ctx_m.get("ple_quant") or _arg_get(args, "ple_quant", "none")),
        "mtp_quant": str(ctx_m.get("mtp_quant") or _arg_get(args, "mtp_quant", "none")),
        "packaging_mode": str(ctx_m.get("pkg_mode") or _arg_get(args, "packaging_mode", "complete")),
        "preset": preset, "mode": ctx_m.get("mode") or _arg_get(args, "mode"),
        "block_ldl": resolved_ldl, "ldlq_block_size": ldlq_ov, "viterbi_warmup_steps": warm_ov,
        "pv_tune": (bool(pv_res.get("promoted") != "pre_pv") if isinstance(pv_res, Mapping) else bool(_arg_get(args, "pv_tune", False))), "pv_corpus_sha256": pv_sha,
        "deterministic": bool(ctx_m.get("deterministic") or _arg_get(args, "deterministic", False)), "utq_version": eff_version,
        **{k: _arg_get(args, k) for k in _DIRECT_ARG_KEYS},
    }
    if _arg_get(args, "vision_bpw") is not None:
        cparams.update(vision_bpw=_arg_get(args, "vision_bpw"), exclude_prefix=_arg_get(args, "exclude_prefix"))
    for opt_k in ("tensor_parallel_size", "gpu_memory_utilization", "reserve_gib", "kv_gib", "fixed_overhead_gib", "offload_pattern"):
        if (opt_v := _arg_get(args, opt_k)) is not None:
            cparams[opt_k] = opt_v

    plan.update({"schema_version": PLAN_SCHEMA_VERSION, "plan_format": PLAN_FORMAT_V2, "byte_breakdown": compute_checkpoint_byte_breakdown(odir), "convert_params": cparams})
    if mname:
        plan["model_dir_name"] = mname
    plan.setdefault("scope", eff_scope)
    if "avg_quant_bpw" not in plan and (bpws := [float(v.get("bpw", 0.5 * int(v["bpw_x2"]))) for v in plan["layers"].values() if isinstance(v, Mapping) and "bpw_x2" in v]):
        plan["avg_quant_bpw"] = round(sum(bpws) / len(bpws), 4)
    if "rate_spec" not in plan and eff_bpw is not None:
        plan["rate_spec"] = str(eff_bpw)
    plan["provenance"] = {
        "encoder_tag": enc_tag, "model_dir_name": mname or None, "model_revision": model_rev, "pv_corpus_sha256": pv_sha,
        "utq_version": eff_version, "created_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    if plan.get("source_repo_id"):
        plan["provenance"]["source_repo_id"] = plan["source_repo_id"]
    if isinstance(pv_res, Mapping):
        plan["provenance"]["pv_promoted"] = bool(pv_res.get("promoted") != "pre_pv")
        plan["provenance"]["pv_gate_passed"] = pv_res.get("gate_passed")
        plan["provenance"]["pv_gate_reason"] = pv_res.get("gate_reason")
    return sanitize_public_value(plan)


def write_resolved_plan(out_dir: pathlib.Path | str, plan_obj: Mapping[str, Any]) -> pathlib.Path:
    """Atomically write sanitized `utq_plan.json` into `out_dir`."""
    dst = pathlib.Path(out_dir) / "utq_plan.json"
    write_json_atomic(dst, sanitize_public_value(plan_obj))
    return dst


def extract_explicit_argv_flags(raw_argv: Sequence[str] | None) -> set[str]:
    """Return the set of CLI option flags explicitly present in `raw_argv` before `--`."""
    flags: set[str] = set()
    for raw_tok in raw_argv or ():
        tok = str(raw_tok)
        if tok == "--":
            break
        if tok.startswith("--") and len(tok) > 2:
            flags.add(tok.split("=", 1)[0])
        elif tok.startswith("-") and len(tok) >= 2 and not tok[1].isdigit():
            flags.add("-tp" if (tok == "-tp" or tok.startswith("-tp=")) else tok[:2])
    return flags


def apply_plan_replay_defaults(
    args: argparse.Namespace,
    plan_obj: Mapping[str, Any],
    raw_argv: Sequence[str] | None = None,
    *,
    skip_budget_fields: bool = False,
) -> list[str]:
    """Restore saved `convert_params` onto `args` for flags absent from `raw_argv`; return restored attrs."""
    if not isinstance(cparams := plan_obj.get("convert_params") if isinstance(plan_obj, Mapping) else None, Mapping):
        return []
    explicit, ns, restored = extract_explicit_argv_flags(raw_argv), vars(args), []
    exp_budgets = {dest for dest, opts in _BUDGET_FIELDS if any(o in explicit for o in opts)}
    if exp_budgets or skip_budget_fields:
        for dest, _ in _BUDGET_FIELDS:
            if dest not in exp_budgets and ns.get(dest) is not None:
                ns[dest] = None
    else:
        for dest, _ in _BUDGET_FIELDS:
            if (val := cparams.get(dest)) is not None:
                if (dest not in ns) or (ns.get(dest) != val):
                    restored.append(dest)
                ns[dest] = val
                for other_dest, _ in _BUDGET_FIELDS:
                    if other_dest != dest and ns.get(other_dest) is not None:
                        ns[other_dest] = None
                break
    skip_plan_only, exp_preset = (skip_budget_fields or ("bpw" in exp_budgets)), ("--preset" in explicit)
    calibration_override = explicit & {"--dataset", "--corpus", "--mix-corpus", "--hessian-dir", "--allow-rtn-fallback"}
    for dest in _NON_BUDGET_KEYS:
        if calibration_override and dest in {"dataset", "chat_template", "mix_weights"}:
            continue
        if dest == "mix_weights" and ns.get("dataset") == "diverse":
            continue
        opts = _CUSTOM_OPTS.get(dest, (f"--{dest.replace('_', '-')}",))
        if any(o in explicit for o in opts) or (skip_plan_only and dest in _PLANNING_ONLY) or (exp_preset and dest in ("ldlq_block_size", "viterbi_warmup_steps")):
            continue
        if (dest == "capture_lm_head_fisher" and "--no-lm-head-fisher" in explicit) or (dest == "no_lm_head_fisher" and "--capture-lm-head-fisher" in explicit):
            ns[dest] = False
            continue
        if (val := cparams.get(dest)) is None:
            continue
        if dest == "exclude_proj" and isinstance(val, (list, tuple)) and not (val := ",".join(str(x) for x in val if str(x).strip()) or None):
            continue
        if (dest not in ns) or (ns.get(dest) != val):
            ns[dest] = val
            restored.append(dest)
    return restored


__all__ = [
    "PLAN_FORMAT_V2", "PLAN_SCHEMA_VERSION", "apply_plan_replay_defaults", "build_resolved_convert_plan",
    "compute_checkpoint_byte_breakdown", "extract_explicit_argv_flags", "sanitize_public_value", "write_resolved_plan",
]
