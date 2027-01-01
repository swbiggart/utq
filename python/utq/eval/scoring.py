# SPDX-License-Identifier: Apache-2.0
"""Loaded UTQ module verification and student-vs-teacher-cache track scoring."""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import time
from typing import Any, Callable

from .._core.model_specs import is_visual_key
from .._core.paths import require_safe_rel_path
from ..vision.detect import detect_vision_quantization
from .constants import POSITION_BUCKETS
from .kl import kl_metrics_fp64_torch
from .ppl import bootstrap_arm_ci
from .teacher_cache import _reconstruct_teacher_logits, validated_logit_postproc


def verify_loaded_utq_modules(
    student_model: Any,
    utq_cfg: dict[str, Any],
    *,
    passthrough_keys: set[str] | None = None,
    linear_cls: type | None = None,
    moe_cls: type | None = None,
    embed_cls: type | None = None,
) -> dict[str, Any]:
    """Verify loaded UTQ module counts by kind (`dense` / `moe` / `embedding`), handling MoE & tied `lm_head`.

    Accounts for:
      - `UTQMoE` collapsing 3 manifest tensors (`gate_proj`/`up_proj`/`down_proj` or `w1`/`w3`/`w2`)
        per MoE layer into 1 `UTQMoE` module.
      - Tied `lm_head` sharing `embed_tokens` (`tied_weights: true` on `kind="embedding"` when
        `"lm_head"` is not separately quantized or in passthrough), adding 1 `UTQLinear`.
    """
    if linear_cls is None or moe_cls is None or embed_cls is None:
        from utq.hf import UTQEmbedding, UTQLinear, UTQMoE

        linear_cls = linear_cls or UTQLinear
        moe_cls = moe_cls or UTQMoE
        embed_cls = embed_cls or UTQEmbedding

    tensors_cfg = utq_cfg.get("tensors")
    if not isinstance(tensors_cfg, dict):
        raise ValueError("utq_config.json is missing a valid 'tensors' mapping.")

    from ..hf.model_paths import _has_visual_submodule

    has_visual_tower = _has_visual_submodule(student_model)

    expected_dense = 0
    expected_embed = 0
    has_tied_embed = False
    moe_groups: dict[str, set[str]] = {}
    moe_tensor_count = 0

    for pfx, tinfo in tensors_cfg.items():
        if not isinstance(tinfo, dict):
            continue
        if (not has_visual_tower) and is_visual_key(str(pfx)):
            continue
        kind = str(tinfo.get("kind", "dense"))
        if kind == "dense":
            expected_dense += 1
        elif kind == "embedding":
            expected_embed += 1
            if tinfo.get("tied_weights") is True:
                has_tied_embed = True
        elif kind == "moe":
            moe_tensor_count += 1
            if "." not in str(pfx):
                raise ValueError(f"Malformed MoE tensor prefix {pfx!r} in utq_config.json.")
            parent_pfx, leaf = str(pfx).rsplit(".", 1)
            moe_groups.setdefault(parent_pfx, set()).add(leaf)
        else:
            raise ValueError(f"Unsupported UTQ tensor kind {kind!r} for {pfx!r}.")

    for parent_pfx, leaves in moe_groups.items():
        if leaves not in ({"gate_proj", "up_proj", "down_proj"}, {"w1", "w3", "w2"}):
            raise ValueError(
                f"Incomplete MoE tensor triplet under {parent_pfx!r}: {sorted(leaves)} "
                "(expected 3 tensors per UTQMoE layer)."
            )
    expected_moe = len(moe_groups)

    lm_head_mod = getattr(student_model, "lm_head", None)
    tied_lm_head_linear = False
    if has_tied_embed and "lm_head" not in tensors_cfg:
        if passthrough_keys is not None:
            tied_lm_head_linear = ("lm_head.weight" not in passthrough_keys) and (lm_head_mod is not None)
        else:
            tied_lm_head_linear = isinstance(lm_head_mod, linear_cls)
    expected_linear = expected_dense + (1 if tied_lm_head_linear else 0)

    loaded_linear = sum(1 for m in student_model.modules() if isinstance(m, linear_cls))
    loaded_moe = sum(1 for m in student_model.modules() if isinstance(m, moe_cls))
    loaded_embed = sum(1 for m in student_model.modules() if isinstance(m, embed_cls))

    mismatches: list[str] = []
    if loaded_linear != expected_linear:
        tie_note = " (includes +1 tied lm_head)" if tied_lm_head_linear else ""
        mismatches.append(f"dense UTQLinear: loaded {loaded_linear} != expected {expected_linear}{tie_note}")
    if loaded_moe != expected_moe:
        mismatches.append(
            f"moe UTQMoE: loaded {loaded_moe} != expected {expected_moe} "
            f"(from {moe_tensor_count} manifest MoE tensors)"
        )
    if loaded_embed != expected_embed:
        mismatches.append(f"embedding UTQEmbedding: loaded {loaded_embed} != expected {expected_embed}")

    if mismatches:
        raise RuntimeError("UTQ module count mismatch: " + "; ".join(mismatches) + ".")

    return {
        "utq_linear_modules": loaded_linear,
        "utq_moe_modules": loaded_moe,
        "utq_embedding_modules": loaded_embed,
        "tied_lm_head_linear": tied_lm_head_linear,
        "manifest_tensors_by_kind": {
            "dense": expected_dense,
            "moe": moe_tensor_count,
            "embedding": expected_embed,
        },
    }


def _score_student_against_cache(
    *,
    forward_logits_fn: Callable[[list[int]], Any],
    teacher_cache_dir: pathlib.Path,
    device: str,
    confident_threshold: float,
    n_bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    """Score a loaded student model against a frozen FP32 teacher cache on one track."""
    import torch
    from safetensors.torch import load_file

    t0 = time.time()
    try:
        cache_res_name = teacher_cache_dir.resolve().name
    except (ValueError, RuntimeError, OSError):
        cache_res_name = teacher_cache_dir.name
    allowed_subdirs = tuple(dict.fromkeys(n for n in (teacher_cache_dir.name, cache_res_name) if n))

    manifest_p = require_safe_rel_path(
        teacher_cache_dir,
        "teacher_cache_manifest.json",
        "teacher_cache.manifest",
        allowed_snapshot_subdirs=allowed_subdirs,
    )
    t_manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    logit_postproc = validated_logit_postproc(t_manifest)
    lm_p = require_safe_rel_path(
        teacher_cache_dir,
        str(t_manifest["lm_head"]["exported_file"]),
        "teacher_cache.lm_head",
        allowed_snapshot_subdirs=allowed_subdirs,
    )
    lm_tensors = load_file(str(lm_p), device="cpu")
    lm_w = lm_tensors["lm_head.weight"]
    lm_b = lm_tensors.get("lm_head.bias")
    got_sha = hashlib.sha256(lm_w.float().contiguous().numpy().tobytes()).hexdigest()
    exp_sha = t_manifest["lm_head"]["weight_fp32_sha256"]
    if got_sha != exp_sha:
        raise RuntimeError(f"Teacher cache lm_head SHA-256 mismatch: {got_sha} != {exp_sha}")

    on_cuda = device.startswith("cuda") and torch.cuda.is_available()
    lm_w_eval = lm_w.to(device=device, dtype=torch.float32) if on_cuda else lm_w
    lm_b_eval = lm_b.to(device=device, dtype=torch.float32) if (lm_b is not None and on_cuda) else lm_b

    doc_stats: list[dict[str, Any]] = []
    bucket_agg = {
        f"{lo}-{hi}": {
            "tokens": 0,
            "sum_kl": 0.0,
            "sum_rev_kl": 0.0,
            "sum_s_nll": 0.0,
            "sum_t_nll": 0.0,
            "top1": 0,
            "top5": 0,
            "conf_tok": 0,
            "conf_flip": 0,
        }
        for lo, hi in POSITION_BUCKETS
    }
    domain_agg: dict[str, dict[str, Any]] = {}

    min_tok_kl = float("inf")
    neg_tok_cnt = 0
    min_tok_rev_kl = float("inf")
    neg_rev_tok_cnt = 0
    tot_tokens = 0
    tot_rev_kl = 0.0
    tot_s_nll = 0.0
    tot_t_nll = 0.0
    tot_top1 = 0
    tot_top5 = 0
    tot_conf = 0
    tot_conf_flips = 0
    student_logits_dtype: str | None = None

    with torch.no_grad():
        for drec in t_manifest["docs"]:
            did = str(drec["doc_id"])
            dom = str(drec.get("domain", "default"))
            input_ids = [int(x) for x in drec["input_ids"]]
            pos_list = [int(x) for x in drec["scored_positions"]]
            pos_idx = torch.tensor(pos_list, dtype=torch.long)
            tgt_ids = torch.tensor([input_ids[p + 1] for p in pos_list], dtype=torch.long)

            full_logits = forward_logits_fn(input_ids)
            if full_logits.ndim == 3:
                full_logits = full_logits[0]
            s_logits = full_logits[pos_idx.to(full_logits.device)]
            if student_logits_dtype is None:
                student_logits_dtype = str(s_logits.dtype)

            shard_p = require_safe_rel_path(
                teacher_cache_dir,
                str(drec["shard"]),
                f"teacher_cache.doc[{did}]",
                allowed_snapshot_subdirs=allowed_subdirs,
            )
            shard_data = load_file(str(shard_p), device="cpu")
            t_logits = _reconstruct_teacher_logits(
                shard_data["hidden_states"], lm_w_eval, lm_b_eval, device=device, logit_postproc=logit_postproc
            )
            res = kl_metrics_fp64_torch(
                t_logits,
                s_logits,
                tgt_ids,
                confident_threshold=confident_threshold,
                compute_device=device,
            )

            kl_vec = res["kl_tok"].tolist()
            rkl_vec = res["rev_kl_tok"].tolist()
            t_nll_vec = res["teacher_nll_tok"].tolist()
            s_nll_vec = res["student_nll_tok"].tolist()
            t1_vec = res["top1_hit"].tolist()
            t5_vec = res["top5_hit"].tolist()
            conf_vec = res["confident_mask"].tolist()
            cflip_vec = res["confident_flip_mask"].tolist()

            d_tok = len(kl_vec)
            d_kl = math.fsum(kl_vec)
            d_rkl = math.fsum(rkl_vec)
            d_tnll = math.fsum(t_nll_vec)
            d_snll = math.fsum(s_nll_vec)
            d_t1 = sum(1 for x in t1_vec if x)
            d_t5 = sum(1 for x in t5_vec if x)
            d_conf = sum(1 for x in conf_vec if x)
            d_cflip = sum(1 for x in cflip_vec if x)

            min_tok_kl = min(min_tok_kl, res["min_token_kl"])
            neg_tok_cnt += int(res["neg_kl_token_count"])
            min_tok_rev_kl = min(min_tok_rev_kl, res["min_token_rev_kl"])
            neg_rev_tok_cnt += int(res["neg_rev_kl_token_count"])

            tot_tokens += d_tok
            tot_rev_kl += d_rkl
            tot_t_nll += d_tnll
            tot_s_nll += d_snll
            tot_top1 += d_t1
            tot_top5 += d_t5
            tot_conf += d_conf
            tot_conf_flips += d_cflip

            da = domain_agg.setdefault(
                dom,
                {
                    "n_docs": 0,
                    "tokens": 0,
                    "sum_kl": 0.0,
                    "sum_rev_kl": 0.0,
                    "sum_s_nll": 0.0,
                    "sum_t_nll": 0.0,
                    "top1": 0,
                    "top5": 0,
                    "conf_tok": 0,
                    "conf_flip": 0,
                },
            )
            da["n_docs"] += 1
            da["tokens"] += d_tok
            da["sum_kl"] += d_kl
            da["sum_rev_kl"] += d_rkl
            da["sum_s_nll"] += d_snll
            da["sum_t_nll"] += d_tnll
            da["top1"] += d_t1
            da["top5"] += d_t5
            da["conf_tok"] += d_conf
            da["conf_flip"] += d_cflip

            for p_pos, kv, rkv, sn, tn, h1, h5, cm, cf in zip(
                pos_list, kl_vec, rkl_vec, s_nll_vec, t_nll_vec, t1_vec, t5_vec, conf_vec, cflip_vec
            ):
                pos_1idx = p_pos + 1
                for lo, hi in POSITION_BUCKETS:
                    if lo <= pos_1idx <= hi:
                        ba = bucket_agg[f"{lo}-{hi}"]
                        ba["tokens"] += 1
                        ba["sum_kl"] += kv
                        ba["sum_rev_kl"] += rkv
                        ba["sum_s_nll"] += sn
                        ba["sum_t_nll"] += tn
                        ba["top1"] += int(bool(h1))
                        ba["top5"] += int(bool(h5))
                        ba["conf_tok"] += int(bool(cm))
                        ba["conf_flip"] += int(bool(cf))
                        break

            doc_stats.append({
                "doc_id": did,
                "domain": dom,
                "tokens": d_tok,
                "sum_kl": d_kl,
                "sum_rev_kl": d_rkl,
                "sum_student_nll": d_snll,
                "sum_teacher_nll": d_tnll,
                "top1_matches": d_t1,
                "top5_matches": d_t5,
                "confident_tokens": d_conf,
                "confident_flips": d_cflip,
            })
            del full_logits, s_logits, t_logits, shard_data

    arm_ci = bootstrap_arm_ci(doc_stats, metric_sum_key="sum_kl", n_bootstrap=n_bootstrap, seed=seed)
    t_ppl = math.exp(min(tot_t_nll / max(tot_tokens, 1), 30.0))
    s_ppl = math.exp(min(tot_s_nll / max(tot_tokens, 1), 30.0))
    conf_rate = (tot_conf_flips / tot_conf) if tot_conf > 0 else 0.0

    def _finalize_bucket(b: dict[str, Any]) -> dict[str, Any]:
        n = b["tokens"]
        if n == 0:
            return {
                "tokens": 0,
                "mean_kl": None,
                "mean_rev_kl": None,
                "teacher_ppl": None,
                "student_ppl": None,
                "delta_ppl": None,
                "top1_pct": None,
                "top5_pct": None,
                "confident_tokens": 0,
                "confident_flips": 0,
                "confident_flip_pct": None,
            }
        tp = math.exp(min(b["sum_t_nll"] / n, 30.0))
        sp = math.exp(min(b["sum_s_nll"] / n, 30.0))
        ct = b["conf_tok"]
        cf = b["conf_flip"]
        return {
            "tokens": n,
            "mean_kl": b["sum_kl"] / n,
            "mean_rev_kl": b["sum_rev_kl"] / n,
            "teacher_ppl": tp,
            "student_ppl": sp,
            "delta_ppl": sp - tp,
            "top1_pct": 100.0 * b["top1"] / n,
            "top5_pct": 100.0 * b["top5"] / n,
            "confident_tokens": ct,
            "confident_flips": cf,
            "confident_flip_pct": (100.0 * cf / ct) if ct > 0 else 0.0,
        }

    return {
        "track": t_manifest["track"],
        "panel_sha256": t_manifest["panel_sha256"],
        "teacher_zero_swap_self_kl": t_manifest["zero_swap_self_kl_floor"]["mean_kl"],
        "dropped_empty_assistant_docs": int(t_manifest.get("dropped_empty_assistant_docs", 0)),
        "student_logits_dtype": student_logits_dtype,
        "summary": {
            "n_docs": len(doc_stats),
            "scored_tokens": tot_tokens,
            "mean_kl": arm_ci["point"],
            "median_doc_kl": arm_ci["median_doc"],
            "kl_bootstrap_se": arm_ci["bootstrap_se"],
            "kl_ci95": arm_ci["ci95"],
            "mean_rev_kl": tot_rev_kl / max(tot_tokens, 1),
            "min_token_kl": min_tok_kl if math.isfinite(min_tok_kl) else 0.0,
            "neg_kl_token_count": neg_tok_cnt,
            "min_token_rev_kl": min_tok_rev_kl if math.isfinite(min_tok_rev_kl) else 0.0,
            "neg_rev_kl_token_count": neg_rev_tok_cnt,
            "teacher_ppl": t_ppl,
            "student_ppl": s_ppl,
            "delta_ppl": s_ppl - t_ppl,
            "delta_ppl_pct": 100.0 * (s_ppl - t_ppl) / max(t_ppl, 1e-12),
            "top1_pct": 100.0 * tot_top1 / max(tot_tokens, 1),
            "top5_pct": 100.0 * tot_top5 / max(tot_tokens, 1),
            "confident_threshold": float(confident_threshold),
            "confident_tokens": tot_conf,
            "confident_flips": tot_conf_flips,
            "confident_flip_rate": conf_rate,
            "confident_flip_pct": 100.0 * conf_rate,
        },
        "by_position_bucket": {k: _finalize_bucket(v) for k, v in bucket_agg.items()},
        "by_domain": {k: {**_finalize_bucket(v), "n_docs": v["n_docs"]} for k, v in domain_agg.items()},
        "elapsed_s": round(time.time() - t0, 2),
        "doc_stats": doc_stats,
    }


_NON_WEIGHT_PLE_DTYPES = frozenset({
    "bool", "byte", "int8", "int16", "int32", "int64", "long", "short", "uint8", "uint16", "uint32", "uint64",
})
_NON_WEIGHT_PLE_TOKENS = ("scale", "index", "indices", "offset", "mask", "prime")
_PLE_DTYPE_ALIASES = {
    "bf16": "bfloat16", "bfloat16": "bfloat16", "f16": "float16", "fp16": "float16", "half": "float16",
    "float16": "float16", "f32": "float32", "fp32": "float32", "float32": "float32", "f64": "float64",
    "fp64": "float64", "float64": "float64", "f8_e4m3": "float8_e4m3fn", "fp8_e4m3": "float8_e4m3fn",
    "int8_ple_gs64": "int8_gs64", "int8_gs64": "int8_gs64",
    "float8_e4m3fn": "float8_e4m3fn", "nf4_gs64": "nf4_gs64", "nf4_ple_gs64": "nf4_gs64",
}


def _norm_dtype_str(raw: Any) -> str:
    s = str(raw).strip()
    if s.startswith("torch."):
        s = s[len("torch.") :]
    return _PLE_DTYPE_ALIASES.get(s.lower(), s)


def detect_source_ple_encoding(
    utq_cfg: dict[str, Any] | None = None,
    model_dir: pathlib.Path | None = None,
) -> str | None:
    if isinstance(utq_cfg, dict):
        feats = utq_cfg.get("required_features")
        if isinstance(feats, list) and "int8_ple_gs64" in feats:
            return "int8_gs64"
        if isinstance(feats, list) and "nf4_ple_gs64" in feats:
            return "nf4_gs64"
        if utq_cfg.get("ple_embedding_dtype"):
            return _norm_dtype_str(utq_cfg["ple_embedding_dtype"])
    if model_dir is not None and model_dir.is_dir():
        cfg_p = model_dir / "config.json"
        if cfg_p.is_file():
            try:
                cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
                qcfg = cfg.get("quantization_config")
                if isinstance(qcfg, dict):
                    qfeats = qcfg.get("required_features")
                    if isinstance(qfeats, list) and "int8_ple_gs64" in qfeats:
                        return "int8_gs64"
                    if isinstance(qfeats, list) and "nf4_ple_gs64" in qfeats:
                        return "nf4_gs64"
                    if qcfg.get("ple_embedding_dtype"):
                        return _norm_dtype_str(qcfg["ple_embedding_dtype"])
                tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
                if isinstance(tc, dict) and tc.get("ple_embedding_dtype"):
                    return _norm_dtype_str(tc["ple_embedding_dtype"])
                if isinstance(cfg, dict) and cfg.get("ple_embedding_dtype"):
                    return _norm_dtype_str(cfg["ple_embedding_dtype"])
            except (OSError, ValueError):
                pass
    return None


def detect_ple_precision(
    student_model: Any,
    *,
    utq_cfg: dict[str, Any] | None = None,
    model_dir: pathlib.Path | None = None,
) -> tuple[str, str]:
    """Return `(source_ple_encoding, runtime_ple_dtype)` separating checkpoint encoding from live tensors."""
    live_dtypes: set[str] = set()
    ple_tokens = ("ngram_embedding", "ple_embedding", "per_layer_embed")
    if student_model is not None:
        for attr_iter in ("named_parameters", "named_buffers"):
            fn = getattr(student_model, attr_iter, None)
            if callable(fn):
                for name, tensor in fn():
                    lname = str(name).lower()
                    if not any(tok in lname for tok in ple_tokens):
                        continue
                    if any(skip in lname for skip in _NON_WEIGHT_PLE_TOKENS):
                        continue
                    dt = getattr(tensor, "dtype", None)
                    if dt is None:
                        continue
                    dt_norm = _norm_dtype_str(dt)
                    if dt_norm.lower() in _NON_WEIGHT_PLE_DTYPES:
                        if dt_norm.lower() == "uint8" and lname.endswith(".weight"):
                            live_dtypes.add(dt_norm)
                        continue
                    live_dtypes.add(dt_norm)
        mods_fn = getattr(student_model, "named_modules", None)
        if callable(mods_fn):
            for name, mod in mods_fn():
                lname = str(name).lower()
                if any(tok in lname for tok in ple_tokens) or "ple" in type(mod).__name__.lower():
                    for d_attr in ("active_ple_dtype", "ple_dtype", "_ple_dtype", "weight_dtype"):
                        dv = getattr(mod, d_attr, None)
                        if dv is not None:
                            dt_norm = _norm_dtype_str(dv)
                            if dt_norm.lower() not in _NON_WEIGHT_PLE_DTYPES:
                                live_dtypes.add(dt_norm)
    if len(live_dtypes) == 1:
        runtime_ple = next(iter(live_dtypes))
    elif len(live_dtypes) > 1:
        runtime_ple = "mixed:" + ",".join(sorted(live_dtypes))
    else:
        runtime_ple = "none"

    declared = detect_source_ple_encoding(utq_cfg, model_dir)
    source_ple = declared if declared is not None else runtime_ple
    return source_ple, runtime_ple


def detect_active_ple_dtype(
    student_model: Any,
    *,
    utq_cfg: dict[str, Any] | None = None,
    model_dir: pathlib.Path | None = None,
) -> str:
    """Identify effective PLE precision combining source encoding and runtime materialization dtype."""
    source_ple, runtime_ple = detect_ple_precision(student_model, utq_cfg=utq_cfg, model_dir=model_dir)
    if source_ple != "none" and runtime_ple == "none":
        return f"declared:{source_ple}"
    if source_ple != "none" and source_ple != runtime_ple:
        return f"{source_ple}->materialized:{runtime_ple}"
    return runtime_ple


def build_evaluation_identity(
    *,
    active_ple_dtype: str,
    teacher: str | None,
    teacher_revision: str | None,
    cached_manifests: dict[str, dict[str, Any]],
    track_reports: dict[str, dict[str, Any]],
    utq_config_sha256: str | None,
    cuda_runtime_sha256: str | None,
    engine_kind: str,
    fp32_lm_head: bool,
    enable_thinking: bool | None,
    add_bos: bool | None,
    source_ple_encoding: str | None = None,
    runtime_ple_dtype: str | None = None,
    utq_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build deterministic `evaluation_identity` provenance block binding teacher, panels, runtime, and PLE dtype."""
    vision = detect_vision_quantization(utq_cfg or {})
    body: dict[str, Any] = {
        "vision_quantization": vision, "eval_scope": vision["eval_scope"],
        "active_ple_dtype": str(active_ple_dtype),
        "teacher": teacher,
        "teacher_revision": teacher_revision,
        "teacher_lm_head_sha256": {
            tk: (m.get("lm_head") or {}).get("weight_fp32_sha256")
            for tk, m in sorted(cached_manifests.items())
            if isinstance(m, dict)
        },
        "panel_sha256_by_track": {
            tk: td.get("panel_sha256")
            for tk, td in sorted(track_reports.items())
            if isinstance(td, dict)
        },
        "utq_config_sha256": utq_config_sha256,
        "cuda_runtime_sha256": cuda_runtime_sha256,
        "engine_kind": str(engine_kind),
        "fp32_lm_head": bool(fp32_lm_head),
        "enable_thinking": enable_thinking,
        "add_bos": add_bos,
    }
    postproc = {
        tk: transform
        for tk, m in sorted(cached_manifests.items())
        if isinstance(m, dict) and (transform := (m.get("lm_head") or {}).get("logit_postproc")) is not None
    }
    if postproc:
        body["teacher_logit_postproc"] = postproc
    if source_ple_encoding is not None:
        body["source_ple_encoding"] = str(source_ple_encoding)
    if runtime_ple_dtype is not None:
        body["runtime_ple_dtype"] = str(runtime_ple_dtype)
    raw = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    body["identity_sha256"] = hashlib.sha256(raw).hexdigest()
    return body


__all__ = [
    "_score_student_against_cache",
    "build_evaluation_identity",
    "detect_active_ple_dtype",
    "detect_ple_precision",
    "verify_loaded_utq_modules",
]
