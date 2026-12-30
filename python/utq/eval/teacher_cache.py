# SPDX-License-Identifier: Apache-2.0
"""BF16 teacher loading, track-scoped cache validation, and FP32 hidden-state capture."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import pathlib
import re
from typing import Any

from .._core.paths import write_json_atomic
from .constants import SCHEMA_TEACHER_CACHE
from .footprint import sha256_file
from .kl import kl_metrics_fp64_torch
from .ppl import bootstrap_arm_ci

MAX_TEACHER_SELF_KL = 0.01


def _normalize_teacher_spec(spec: str | None) -> str | None:
    if spec is None:
        return None
    s = str(spec).strip()
    if not s:
        return None
    p = pathlib.Path(s)
    if p.exists():
        return str(p.resolve())
    return s


def _resolve_track_cache_dir(base_cache_root: pathlib.Path, track_name: str) -> pathlib.Path:
    """Resolve track-scoped cache subdirectory; fail closed if root holds a different track."""
    scoped = base_cache_root / track_name
    if (scoped / "teacher_cache_manifest.json").is_file():
        return scoped
    root_manifest_p = base_cache_root / "teacher_cache_manifest.json"
    if root_manifest_p.is_file():
        m_obj = json.loads(root_manifest_p.read_text(encoding="utf-8"))
        if not isinstance(m_obj, dict):
            raise ValueError(f"Teacher cache manifest at {root_manifest_p} must be a JSON object.")
        cached_track = str(m_obj.get("track") or "")
        if cached_track != track_name:
            raise ValueError(
                f"Teacher cache at {base_cache_root} belongs to track {cached_track!r}, "
                f"not requested track {track_name!r}; refusing to reuse mismatched track cache."
            )
        return base_cache_root
    return scoped


def validated_logit_postproc(manifest: dict[str, Any]) -> dict | None:
    head = manifest.get("lm_head", {})
    if not isinstance(head, dict):
        raise ValueError("Invalid teacher cache lm_head: expected object")
    logit_postproc = head.get("logit_postproc")
    if logit_postproc is not None:
        if not isinstance(logit_postproc, dict):
            raise ValueError("Invalid teacher cache logit_postproc: expected object")
        for field in ("scale", "softcap"):
            val = logit_postproc.get(field)
            if val is not None and (
                isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val <= 0
            ):
                raise ValueError(f"Invalid teacher cache logit_postproc[{field!r}]={val!r}: expected finite > 0")
    return logit_postproc


def validate_teacher_cache_manifest(
    manifest: dict[str, Any],
    *,
    expected_track: str,
    panel_path: pathlib.Path | None = None,
    teacher_spec: str | None = None,
    teacher_revision: str | None = None,
    max_len: int | None = None,
    wikitext_n_ctx: int | None = None,
    max_docs: int | None = None,
    enable_thinking: bool | None = None,
    add_bos: bool | None = None,
    fp32_lm_head: bool = True,
    require_floor: bool = False,
) -> None:
    """Fail closed with ValueError if a reused teacher cache manifest disagrees with requested settings."""
    if manifest.get("schema") != SCHEMA_TEACHER_CACHE:
        raise ValueError(
            f"Invalid teacher cache schema {manifest.get('schema')!r} (expected {SCHEMA_TEACHER_CACHE!r})."
        )
    cached_track = manifest.get("track")
    if cached_track != expected_track:
        raise ValueError(
            f"Teacher cache track mismatch: cached {cached_track!r} != requested {expected_track!r}."
        )

    if panel_path is not None:
        exp_sha = sha256_file(panel_path)
        got_sha = manifest.get("panel_sha256")
        if got_sha != exp_sha:
            raise ValueError(
                f"Teacher cache panel_sha256 mismatch for track {expected_track!r}: "
                f"cached {got_sha!r} != requested {exp_sha!r}."
            )

    if teacher_spec is not None:
        if "teacher" not in manifest or manifest.get("teacher") is None:
            raise ValueError(
                f"Teacher cache manifest is missing 'teacher' provenance; cannot verify against {teacher_spec!r}."
            )
        if _normalize_teacher_spec(manifest.get("teacher")) != _normalize_teacher_spec(teacher_spec):
            raise ValueError(
                f"Teacher cache teacher mismatch: cached {manifest.get('teacher')!r} != requested {teacher_spec!r}."
            )
        if "teacher_revision" not in manifest or manifest.get("teacher_revision") != teacher_revision:
            raise ValueError(
                f"Teacher cache teacher_revision mismatch: "
                f"cached {manifest.get('teacher_revision')!r} != requested {teacher_revision!r}."
            )
    elif teacher_revision is not None:
        if manifest.get("teacher_revision") != teacher_revision:
            raise ValueError(
                f"Teacher cache teacher_revision mismatch: "
                f"cached {manifest.get('teacher_revision')!r} != requested {teacher_revision!r}."
            )

    if expected_track == "wikitext2":
        if wikitext_n_ctx is not None and manifest.get("wikitext_n_ctx") != int(wikitext_n_ctx):
            raise ValueError(
                f"Teacher cache wikitext_n_ctx mismatch: "
                f"cached {manifest.get('wikitext_n_ctx')!r} != requested {int(wikitext_n_ctx)!r}."
            )
        if "add_bos" not in manifest:
            raise ValueError("Teacher cache manifest is missing 'add_bos' setting for wikitext2.")
        if add_bos is not None and manifest.get("add_bos") != bool(add_bos):
            raise ValueError(
                f"Teacher cache add_bos mismatch: cached {manifest.get('add_bos')!r} != requested {bool(add_bos)!r}."
            )
    else:
        if max_len is not None and manifest.get("max_len") != int(max_len):
            raise ValueError(
                f"Teacher cache max_len mismatch: cached {manifest.get('max_len')!r} != requested {int(max_len)!r}."
            )
        if "enable_thinking" not in manifest:
            raise ValueError(f"Teacher cache manifest is missing 'enable_thinking' for track {expected_track!r}.")
        if (enable_thinking is not None or panel_path is not None) and (
            manifest.get("enable_thinking") != enable_thinking
        ):
            raise ValueError(
                f"Teacher cache enable_thinking mismatch: "
                f"cached {manifest.get('enable_thinking')!r} != requested {enable_thinking!r}."
            )

    if "max_docs" not in manifest:
        raise ValueError("Teacher cache manifest is missing 'max_docs'.")
    if panel_path is not None or max_docs is not None:
        req_max_docs = int(max_docs) if max_docs is not None else None
        if manifest.get("max_docs") != req_max_docs:
            raise ValueError(
                f"Teacher cache max_docs mismatch: cached {manifest.get('max_docs')!r} != requested {req_max_docs!r}."
            )

    if "fp32_lm_head" not in manifest or manifest.get("fp32_lm_head") != bool(fp32_lm_head):
        raise ValueError(
            f"Teacher cache fp32_lm_head mismatch: "
            f"cached {manifest.get('fp32_lm_head')!r} != requested {bool(fp32_lm_head)!r}."
        )

    validated_logit_postproc(manifest)
    if "zero_swap_self_kl_floor" not in manifest:
        if require_floor:
            raise ValueError("Teacher cache is missing zero_swap_self_kl_floor. Regenerate the teacher cache.")
        return
    floor_obj = manifest.get("zero_swap_self_kl_floor")
    floor_kl = floor_obj.get("mean_kl") if isinstance(floor_obj, dict) else None
    try:
        floor_val = float(floor_kl)
    except (TypeError, ValueError):
        raise ValueError(
            f"Teacher cache has invalid zero_swap_self_kl_floor.mean_kl={floor_kl!r}; "
            "regenerate the teacher cache."
        ) from None
    if not math.isfinite(floor_val) or floor_val < -1e-6 or floor_val > MAX_TEACHER_SELF_KL:
        raise ValueError(
            f"Teacher cache zero_swap_self_kl_floor.mean_kl={floor_val!r} is outside "
            f"[-1e-6, {MAX_TEACHER_SELF_KL}]; regenerate the teacher cache."
        )


def _load_bf16_teacher_model(
    model_id_or_dir: str,
    device: str,
    *,
    revision: str | None = None,
    trust_remote_code: bool = False,
) -> Any:
    import torch
    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM

    rev_kw: dict[str, Any] = {"revision": revision} if revision else {}
    cfg = AutoConfig.from_pretrained(model_id_or_dir, trust_remote_code=trust_remote_code, **rev_kw)
    archs = list(getattr(cfg, "architectures", []) or [])
    tf_major = int(str(getattr(transformers, "__version__", "4")).split(".", 1)[0])
    dtype_kw = "dtype" if tf_major >= 5 else "torch_dtype"
    load_kw: dict[str, Any] = {
        dtype_kw: torch.bfloat16,
        "device_map": {"": device},
        "trust_remote_code": trust_remote_code,
        **rev_kw,
    }
    model = None
    for cls_name in archs:
        if "ConditionalGeneration" in cls_name:
            cls = getattr(transformers, cls_name, None)
            if cls is not None:
                model = cls.from_pretrained(model_id_or_dir, **load_kw)
                break
    if model is None:
        model = AutoModelForCausalLM.from_pretrained(model_id_or_dir, **load_kw)
    model.eval()
    return model


def _locate_lm_head(model: Any) -> tuple[str, Any]:
    out_emb = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    if out_emb is not None:
        for name, mod in model.named_modules():
            if mod is out_emb:
                return name, mod
    if hasattr(model, "lm_head"):
        return "lm_head", model.lm_head
    raise RuntimeError("Could not locate `lm_head` module on model.")


def extract_logit_postproc(config: Any) -> dict[str, float | None] | None:
    """Describe the text decoder's output scaling and final soft cap, in forward order."""
    def field(obj: Any, key: str) -> Any:
        return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)

    cfg = field(config, "text_config") or config
    root_type = str(field(config, "model_type") or "").lower()
    text_type = str(field(cfg, "model_type") or "").lower()

    def finite_pos(key: str) -> float | None:
        try:
            value = float(field(cfg, key))
        except (TypeError, ValueError, OverflowError):
            return None
        return value if (math.isfinite(value) and value > 0.0) else None

    scale = finite_pos("output_multiplier")
    if scale is None:
        scale = finite_pos("lm_head_multiplier")
    if scale is None and root_type != "cohere2_vision":
        scale = finite_pos("logit_scale")
    if scale is None and root_type != "minicpm3" and text_type != "minicpm3":
        raw_scaling = finite_pos("logits_scaling")
        if raw_scaling is not None:
            if root_type.startswith("hyperclova") or text_type.startswith("hyperclova"):
                scale = raw_scaling
            else:
                scale = 1.0 / raw_scaling
    if scale == 1.0 or (scale is not None and (not math.isfinite(scale) or scale <= 0.0)):
        scale = None
    if root_type == "gemma3":
        cap = None
    else:
        cap = finite_pos("final_logit_softcapping")
        if cap is None:
            cap = finite_pos("logits_soft_cap")
    if scale is None and cap is None:
        return None
    return {"scale": scale, "softcap": cap}


def _reconstruct_teacher_logits(
    hidden_fp32: Any,
    lm_head_weight: Any,
    lm_head_bias: Any | None = None,
    *,
    device: str = "cuda:0",
    chunk_tokens: int = 256,
    logit_postproc: dict[str, Any] | None = None,
) -> Any:
    import torch
    import torch.nn.functional as F

    dev = torch.device(device)
    w = (
        lm_head_weight
        if (lm_head_weight.device == dev and lm_head_weight.dtype == torch.float32)
        else lm_head_weight.to(device=dev, dtype=torch.float32)
    )
    b = None
    if lm_head_bias is not None:
        b = (
            lm_head_bias
            if (lm_head_bias.device == dev and lm_head_bias.dtype == torch.float32)
            else lm_head_bias.to(device=dev, dtype=torch.float32)
        )

    scale = (logit_postproc or {}).get("scale")
    softcap = (logit_postproc or {}).get("softcap")

    def project(hidden: Any) -> Any:
        logits = F.linear(hidden.to(device=dev, dtype=torch.float32), w, b)
        if scale is not None:
            logits = logits * float(scale)
        if softcap is not None:
            cap = float(softcap)
            logits = torch.tanh(logits / cap) * cap
        return logits

    n_tok = int(hidden_fp32.shape[0])
    if dev.type == "cuda" and n_tok <= 4096:
        return project(hidden_fp32)
    parts = []
    for i in range(0, n_tok, chunk_tokens):
        parts.append(project(hidden_fp32[i : i + chunk_tokens]).cpu())
    return torch.cat(parts, dim=0)


def _capture_teacher_track(
    *,
    teacher_model: Any,
    seqs: list[dict[str, Any]],
    track_name: str,
    panel_path: pathlib.Path,
    cache_dir: pathlib.Path,
    device: str,
    confident_threshold: float,
    n_bootstrap: int,
    seed: int,
    teacher_spec: str | None = None,
    teacher_revision: str | None = None,
    max_len: int | None = None,
    wikitext_n_ctx: int | None = None,
    max_docs: int | None = None,
    enable_thinking: bool | None = None,
    add_bos: bool | None = None,
    fp32_lm_head: bool = True,
    dropped_empty_assistant_docs: int = 0,
) -> dict[str, Any]:
    """Capture compact FP32 final hidden states + FP32 `lm_head` and measure 0-swap self-KL floor."""
    import torch
    from safetensors.torch import save_file

    cache_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = cache_dir / "docs"
    shards_dir.mkdir(exist_ok=True)

    logit_postproc = extract_logit_postproc(getattr(teacher_model, "config", None))
    lm_head_name, lm_head_mod = _locate_lm_head(teacher_model)
    lm_w_cpu = lm_head_mod.weight.detach().to(dtype=torch.float32, device="cpu").contiguous()
    lm_b_cpu = (
        lm_head_mod.bias.detach().to(dtype=torch.float32, device="cpu").contiguous()
        if getattr(lm_head_mod, "bias", None) is not None
        else None
    )
    lm_w_sha = hashlib.sha256(lm_w_cpu.numpy().tobytes()).hexdigest()

    lm_head_path = cache_dir / "lm_head_fp32.safetensors"
    lm_tensors: dict[str, Any] = {"lm_head.weight": lm_w_cpu}
    if lm_b_cpu is not None:
        lm_tensors["lm_head.bias"] = lm_b_cpu
    save_file(lm_tensors, str(lm_head_path))

    on_cuda = device.startswith("cuda") and torch.cuda.is_available()
    lm_w_dev = lm_w_cpu.to(device=device, dtype=torch.float32) if on_cuda else lm_w_cpu
    lm_b_dev = lm_b_cpu.to(device=device, dtype=torch.float32) if (lm_b_cpu is not None and on_cuda) else lm_b_cpu

    captured_h: list[Any] = []

    def _pre_hook(_mod: Any, inp: tuple[Any, ...]) -> None:
        captured_h.clear()
        captured_h.append(inp[0].detach())

    hook_handle = lm_head_mod.register_forward_pre_hook(_pre_hook)

    doc_entries: list[dict[str, Any]] = []
    self_kl_docs: list[dict[str, Any]] = []
    tot_teacher_nll = 0.0
    tot_scored = 0
    min_self_kl = float("inf")
    neg_self_kl_cnt = 0

    try:
        with torch.no_grad():
            for idx, seq in enumerate(seqs):
                inp = torch.tensor([seq["input_ids"]], dtype=torch.long, device=device)
                pos_idx = torch.tensor(seq["scored_positions"], dtype=torch.long, device=device)
                tgt_ids = inp[0, pos_idx + 1]
                out_logits = teacher_model(input_ids=inp, use_cache=False).logits[0, pos_idx, :]

                h_scored = captured_h[0][0, pos_idx, :].to(dtype=torch.float32, device="cpu").contiguous()
                safe_did = re.sub(r"[^A-Za-z0-9._-]+", "_", seq["doc_id"])
                shard_name = f"doc_{idx:04d}_{safe_did}.safetensors"
                save_file({"hidden_states": h_scored}, str(shards_dir / shard_name))

                rec_logits = _reconstruct_teacher_logits(
                    h_scored, lm_w_dev, lm_b_dev, device=device, logit_postproc=logit_postproc
                )
                self_res = kl_metrics_fp64_torch(
                    rec_logits,
                    out_logits.float(),
                    tgt_ids,
                    confident_threshold=confident_threshold,
                    compute_device=device,
                )
                n_tok = int(pos_idx.numel())
                s_kl_sum = float(self_res["kl_tok"].sum().item())
                t_nll_sum = float(self_res["teacher_nll_tok"].sum().item())
                tot_teacher_nll += t_nll_sum
                tot_scored += n_tok
                min_self_kl = min(min_self_kl, self_res["min_token_kl"])
                neg_self_kl_cnt += int(self_res["neg_kl_token_count"])
                self_kl_docs.append({"doc_id": seq["doc_id"], "tokens": n_tok, "sum_kl": s_kl_sum})
                doc_entries.append({
                    "doc_id": seq["doc_id"],
                    "domain": seq["domain"],
                    "shard": f"docs/{shard_name}",
                    "input_ids": seq["input_ids"],
                    "scored_positions": seq["scored_positions"],
                    "scored_tokens": n_tok,
                    "bos_count": seq["bos_count"],
                    "teacher_nll_sum": t_nll_sum,
                })
                del inp, pos_idx, tgt_ids, out_logits, rec_logits
    finally:
        hook_handle.remove()

    self_ci = bootstrap_arm_ci(self_kl_docs, metric_sum_key="sum_kl", n_bootstrap=n_bootstrap, seed=seed)
    self_kl_mean = self_ci["point"]
    if not math.isfinite(self_kl_mean) or self_kl_mean < -1e-6 or self_kl_mean > MAX_TEACHER_SELF_KL:
        raise RuntimeError(
            f"Teacher logit reconstruction mismatch (or extreme BF16 logit rounding): "
            f"zero_swap_self_kl_floor={self_kl_mean!r} is outside [-1e-6, {MAX_TEACHER_SELF_KL}] "
            f"(logit_postproc={logit_postproc!r})."
        )
    manifest = {
        "schema": SCHEMA_TEACHER_CACHE,
        "created_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "track": track_name,
        "panel_sha256": sha256_file(panel_path),
        "teacher": teacher_spec,
        "teacher_revision": teacher_revision,
        "max_len": int(max_len) if (track_name != "wikitext2" and max_len is not None) else None,
        "wikitext_n_ctx": int(wikitext_n_ctx) if (track_name == "wikitext2" and wikitext_n_ctx is not None) else None,
        "max_docs": int(max_docs) if max_docs is not None else None,
        "enable_thinking": enable_thinking if track_name != "wikitext2" else None,
        "add_bos": bool(add_bos) if (track_name == "wikitext2" and add_bos is not None) else None,
        "fp32_lm_head": bool(fp32_lm_head),
        "dropped_empty_assistant_docs": int(dropped_empty_assistant_docs),
        "lm_head": {
            **({"logit_postproc": logit_postproc} if logit_postproc is not None else {}),
            "module_name": lm_head_name,
            "shape": list(lm_w_cpu.shape),
            "weight_fp32_sha256": lm_w_sha,
            "has_bias": lm_b_cpu is not None,
            "exported_file": lm_head_path.name,
        },
        "n_docs": len(doc_entries),
        "scored_tokens": tot_scored,
        "teacher_ppl": math.exp(min(tot_teacher_nll / max(tot_scored, 1), 30.0)),
        "zero_swap_self_kl_floor": {
            "mean_kl": self_ci["point"],
            "ci95": self_ci["ci95"],
            "min_token_kl": min_self_kl if math.isfinite(min_self_kl) else 0.0,
            "neg_kl_token_count": neg_self_kl_cnt,
        },
        "docs": doc_entries,
    }
    write_json_atomic(cache_dir / "teacher_cache_manifest.json", manifest)
    return manifest


__all__ = [
    "MAX_TEACHER_SELF_KL",
    "_capture_teacher_track",
    "_load_bf16_teacher_model",
    "_locate_lm_head",
    "_normalize_teacher_spec",
    "_reconstruct_teacher_logits",
    "_resolve_track_cache_dir",
    "extract_logit_postproc",
    "validate_teacher_cache_manifest",
]
