# SPDX-License-Identifier: Apache-2.0
"""End-to-end UTQ checkpoint evaluation orchestrator (`evaluate_utq_checkpoint`)."""
from __future__ import annotations

import datetime as dt
import gc
import json
import pathlib
import tempfile
import time
from typing import Any

from .._core.paths import assert_contained_file
from ..pack import verify_utq_dir, verify_utq_safetensors
from .constants import (
    DEFAULT_BOOTSTRAP,
    DEFAULT_CONFIDENT_THRESHOLD,
    DEFAULT_SEED,
    SCHEMA_REPORT,
)
from .footprint import (
    _VramMonitor,
    _collect_installed_versions,
    _device_vram_used_bytes,
    measure_disk_footprint,
    sha256_file,
)
from .scoring import (
    _score_student_against_cache,
    build_evaluation_identity,
    detect_active_ple_dtype,
    detect_ple_precision,
    verify_loaded_utq_modules,
)
from .teacher_cache import (
    _capture_teacher_track,
    _load_bf16_teacher_model,
    _locate_lm_head,
    _resolve_track_cache_dir,
    validate_teacher_cache_manifest,
)
from .tokenize import tokenize_panel_sequences, tokenize_wikitext_sequences


def _read_contained_teacher_manifest(cache_dir: pathlib.Path, ctx: str) -> dict[str, Any] | None:
    """Containment-check and load `teacher_cache_manifest.json` under `cache_dir` (allowing Hub snapshots)."""
    try:
        cache_res_name = cache_dir.resolve().name
    except (ValueError, RuntimeError, OSError):
        cache_res_name = cache_dir.name
    allowed_subdirs = tuple(dict.fromkeys(n for n in (cache_dir.name, cache_res_name) if n))
    m_p = assert_contained_file(
        cache_dir,
        "teacher_cache_manifest.json",
        ctx,
        allowed_snapshot_subdirs=allowed_subdirs,
    )
    if m_p is None:
        return None
    return json.loads(m_p.read_text(encoding="utf-8"))


def evaluate_utq_checkpoint(
    *,
    model_spec: str,
    teacher_spec: str | None = None,
    teacher_revision: str | None = None,
    teacher_cache_dir: pathlib.Path | None = None,
    wikitext_path: pathlib.Path | None = None,
    panel_path: pathlib.Path | None = None,
    arm_name: str | None = None,
    device: str = "cuda:0",
    teacher_device: str | None = None,
    max_len: int = 4096,
    wikitext_n_ctx: int = 512,
    max_docs: int | None = None,
    enable_thinking: bool | None = None,
    add_bos: bool | None = None,
    allow_fallback_chat_template: bool = False,
    confident_threshold: float = DEFAULT_CONFIDENT_THRESHOLD,
    n_bootstrap: int = DEFAULT_BOOTSTRAP,
    seed: int = DEFAULT_SEED,
    fp32_lm_head: bool = True,
    allow_materialized: bool = False,
    trust_remote_code: bool = False,
) -> dict[str, Any]:
    """End-to-end UTQ checkpoint evaluation against a BF16 teacher (or cached teacher states)."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer

    import utq.hf
    from utq.hf import UTQEmbedding, UTQLinear, UTQMoE
    from utq.hf.skeleton import _resolve_utq_model_dir

    track_inputs: list[tuple[str, pathlib.Path | None]] = []
    if wikitext_path is not None:
        track_inputs.append(("wikitext2", wikitext_path))
    if panel_path is not None:
        track_inputs.append(("panel", panel_path))
    if not track_inputs and teacher_cache_dir is not None and teacher_cache_dir.is_dir():
        root_m = _read_contained_teacher_manifest(teacher_cache_dir, "teacher_cache.root_manifest")
        if root_m is not None:
            track_inputs.append((str(root_m.get("track") or "default"), None))
        else:
            for sub_dir in sorted(teacher_cache_dir.iterdir()):
                if not sub_dir.is_dir():
                    continue
                sub_obj = _read_contained_teacher_manifest(sub_dir, f"teacher_cache.{sub_dir.name}.manifest")
                if sub_obj is not None:
                    t_label = str(sub_obj.get("track") or sub_dir.name)
                    if t_label != sub_dir.name:
                        raise ValueError(
                            f"Teacher cache directory {sub_dir} has track={t_label!r} != dirname {sub_dir.name!r}."
                        )
                    track_inputs.append((t_label, None))
    if not track_inputs:
        raise ValueError("Specify at least one evaluation input: --wikitext, --panel, or an existing --teacher-cache.")

    t_start = time.time()
    eff_teacher_dev = teacher_device or device

    # Resolve Hub repo IDs once up front and strictly pre-verify the resolved checkpoint directory
    raw_model_path = pathlib.Path(model_spec).expanduser()
    is_hub_repo = not raw_model_path.is_dir()
    model_path = raw_model_path if not is_hub_repo else _resolve_utq_model_dir(model_spec)
    verified_shards = 0
    utq_config_sha: str | None = None
    local_utq_cfg: dict[str, Any] | None = None
    passthrough_keys: set[str] | None = None
    if model_path.is_dir():
        ucfg_p = assert_contained_file(model_path, "utq_config.json", "evaluate_utq_checkpoint")
        if ucfg_p is not None:
            vinfo = verify_utq_dir(model_path, strict_utq=True, strict_align=False)
            verified_shards = int(vinfo["n_utq_shards"])
            utq_config_sha = sha256_file(ucfg_p)
            local_utq_cfg = json.loads(ucfg_p.read_text(encoding="utf-8"))
            idx_p = assert_contained_file(model_path, "model.safetensors.index.json", "evaluate_utq_checkpoint")
            if idx_p is not None:
                idx_obj = json.loads(idx_p.read_text(encoding="utf-8"))
                wmap = idx_obj.get("weight_map") or {}
                utq_shard_set = {
                    str(ti["shard"])
                    for ti in (local_utq_cfg.get("tensors") or {}).values()
                    if isinstance(ti, dict) and "shard" in ti
                }
                passthrough_keys = {str(k) for k, s in wmap.items() if str(s) not in utq_shard_set}
        else:
            utq_shards = [
                p for p in sorted(model_path.glob("*utq*.safetensors")) if "passthrough" not in p.name.lower()
            ]
            for sp in utq_shards:
                verify_utq_safetensors(sp, strict_utq=True, strict_align=False)
                verified_shards += 1

    # Stage 1: Resolve, validate, or capture compact FP32 teacher cache(s) BEFORE loading UTQ student
    tmp_ctx = tempfile.TemporaryDirectory(prefix="utq_eval_teacher_") if teacher_cache_dir is None else None
    base_cache_root = pathlib.Path(tmp_ctx.name) if tmp_ctx is not None else teacher_cache_dir
    assert base_cache_root is not None

    resolved_cache_dirs: dict[str, pathlib.Path] = {}
    missing_tracks: list[tuple[str, pathlib.Path | None]] = []
    cached_manifests: dict[str, dict[str, Any]] = {}
    for tname, ppath in track_inputs:
        cdir = _resolve_track_cache_dir(base_cache_root, tname)
        resolved_cache_dirs[tname] = cdir
        m_obj = _read_contained_teacher_manifest(cdir, f"teacher_cache.{tname}.manifest")
        if m_obj is not None:
            validate_teacher_cache_manifest(
                m_obj,
                expected_track=tname, require_floor=True,
                panel_path=ppath,
                teacher_spec=teacher_spec,
                teacher_revision=teacher_revision,
                max_len=max_len if tname != "wikitext2" else None,
                wikitext_n_ctx=wikitext_n_ctx if tname == "wikitext2" else None,
                max_docs=max_docs,
                enable_thinking=enable_thinking if tname != "wikitext2" else None,
                add_bos=add_bos if tname == "wikitext2" else None,
                fp32_lm_head=fp32_lm_head,
            )
            cached_manifests[tname] = m_obj
        else:
            missing_tracks.append((tname, ppath))

    try:
        if missing_tracks:
            if not teacher_spec:
                raise ValueError(
                    "Missing cached teacher states and --teacher was not provided. "
                    "Pass --teacher <bf16-model-dir-or-repo>."
                )
            rev_kw: dict[str, Any] = {"revision": teacher_revision} if teacher_revision else {}
            tok = AutoTokenizer.from_pretrained(teacher_spec, trust_remote_code=trust_remote_code, **rev_kw)
            teacher_model = _load_bf16_teacher_model(
                teacher_spec,
                eff_teacher_dev,
                revision=teacher_revision,
                trust_remote_code=trust_remote_code,
            )
            try:
                for tname, ppath in missing_tracks:
                    if ppath is None:
                        raise ValueError(f"Track {tname!r} has no cached teacher states and no panel file.")
                    tok_stats: dict[str, Any] = {}
                    eff_bos_val: bool | None = None
                    dropped_empty = 0
                    if tname == "wikitext2":
                        seqs = tokenize_wikitext_sequences(
                            ppath,
                            tok,
                            n_ctx=wikitext_n_ctx,
                            max_docs=max_docs,
                            add_bos=add_bos,
                            stats_out=tok_stats,
                        )
                        eff_bos_val = bool(tok_stats["effective_add_bos"])
                    else:
                        seqs = tokenize_panel_sequences(
                            ppath,
                            tok,
                            max_len=max_len,
                            max_docs=max_docs,
                            enable_thinking=enable_thinking,
                            allow_fallback_chat_template=allow_fallback_chat_template,
                            stats_out=tok_stats,
                        )
                        dropped_empty = int(tok_stats.get("dropped_empty_assistant_docs", 0))
                    cached_manifests[tname] = _capture_teacher_track(
                        teacher_model=teacher_model,
                        seqs=seqs,
                        track_name=tname,
                        panel_path=ppath,
                        cache_dir=resolved_cache_dirs[tname],
                        device=eff_teacher_dev,
                        confident_threshold=confident_threshold,
                        n_bootstrap=n_bootstrap,
                        seed=seed,
                        teacher_spec=teacher_spec,
                        teacher_revision=teacher_revision,
                        max_len=max_len,
                        wikitext_n_ctx=wikitext_n_ctx,
                        max_docs=max_docs,
                        enable_thinking=enable_thinking,
                        add_bos=eff_bos_val,
                        fp32_lm_head=fp32_lm_head,
                        dropped_empty_assistant_docs=dropped_empty,
                    )
            finally:
                del teacher_model
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        # Stage 2: Capture pre-load CUDA baseline BEFORE loading UTQ student
        on_cuda = device.startswith("cuda") and torch.cuda.is_available()
        used_before_bytes = _device_vram_used_bytes(device) if on_cuda else None

        loaded = utq.hf.load(
            str(model_path),
            device=device,
            return_tokenizer=True,
            trust_remote_code=trust_remote_code,
        )
        student_model, _st_tok = loaded if isinstance(loaded, tuple) else (loaded, None)
        native_rt = getattr(student_model, "_utq_cuda_runtime", None)
        if on_cuda and native_rt is None and not allow_materialized:
            raise RuntimeError(
                "utq.hf.load() fell back to materialized weights on CUDA instead of native libutq_cuda_runtime.so. "
                "Pass --allow-materialized to explicitly allow PyTorch materialized evaluation."
            )

        effective_utq_cfg = local_utq_cfg or getattr(student_model, "_utq_config", None)
        if isinstance(effective_utq_cfg, dict):
            mod_counts = verify_loaded_utq_modules(
                student_model,
                effective_utq_cfg,
                passthrough_keys=passthrough_keys,
                linear_cls=UTQLinear,
                moe_cls=UTQMoE,
                embed_cls=UTQEmbedding,
            )
        else:
            mod_counts = {
                "utq_linear_modules": sum(1 for m in student_model.modules() if isinstance(m, UTQLinear)),
                "utq_moe_modules": sum(1 for m in student_model.modules() if isinstance(m, UTQMoE)),
                "utq_embedding_modules": sum(1 for m in student_model.modules() if isinstance(m, UTQEmbedding)),
                "tied_lm_head_linear": False,
                "manifest_tensors_by_kind": None,
            }
        student_model.eval()

        # Measure standalone post-load student VRAM before staging teacher lm_head
        if on_cuda:
            torch.cuda.init()
            torch.cuda.reset_peak_memory_stats(device)
            torch_post_load_b = int(torch.cuda.memory_allocated(device))
            post_load_used_bytes = _device_vram_used_bytes(device)
            post_load_delta_bytes = (
                max(0, post_load_used_bytes - used_before_bytes)
                if (post_load_used_bytes is not None and used_before_bytes is not None)
                else None
            )
        else:
            torch_post_load_b = 0
            post_load_used_bytes = None
            post_load_delta_bytes = None

        # Symmetric FP32 lm_head parity hook
        lm_hook = None
        orig_lm_fwd = None
        lm_mod = None
        fp32_head_active = False
        if fp32_lm_head:
            _lm_name, lm_mod = _locate_lm_head(student_model)
            if isinstance(lm_mod, UTQLinear):
                lm_hook = lm_mod.register_forward_pre_hook(lambda _m, inp: (inp[0].float(),) + inp[1:])
                fp32_head_active = True
            elif hasattr(lm_mod, "weight"):
                orig_lm_fwd = lm_mod.forward

                def _fp32_linear_fwd(x: Any, _mod: Any = lm_mod) -> Any:
                    b = _mod.bias.float() if getattr(_mod, "bias", None) is not None else None
                    return F.linear(x.float(), _mod.weight.float(), b)

                lm_mod.forward = _fp32_linear_fwd
                fp32_head_active = True

        def _fwd(ids: list[int]) -> Any:
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            return student_model(input_ids=inp, use_cache=False).logits

        track_reports: dict[str, Any] = {}
        try:
            with _VramMonitor(
                device=device,
                used_before_bytes=used_before_bytes,
                initial_used_bytes=post_load_used_bytes,
                interval_s=0.1,
                enable_nvidia_smi=on_cuda,
            ) as vram_mon:
                for tname, _ppath in track_inputs:
                    track_reports[tname] = _score_student_against_cache(
                        forward_logits_fn=_fwd,
                        teacher_cache_dir=resolved_cache_dirs[tname],
                        device=device,
                        confident_threshold=confident_threshold,
                        n_bootstrap=n_bootstrap,
                        seed=seed,
                    )
        finally:
            if lm_hook is not None:
                lm_hook.remove()
            if orig_lm_fwd is not None and lm_mod is not None:
                lm_mod.forward = orig_lm_fwd

        torch_peak_b = int(torch.cuda.max_memory_allocated(device)) if on_cuda else 0
        peak_used_bytes = vram_mon.peak_used_bytes if (on_cuda and vram_mon.peak_used_bytes > 0) else None
        peak_delta_bytes = vram_mon.peak_delta_bytes if on_cuda else None
        nvsmi_peak_gib = round(vram_mon.nvidia_smi_peak_mib / 1024.0, 4) if vram_mon.nvidia_smi_peak_mib > 0 else None

        footprint = measure_disk_footprint(model_path)
        footprint["used_before_bytes"] = used_before_bytes
        footprint["post_load_used_bytes"] = post_load_used_bytes
        footprint["post_load_delta_bytes"] = post_load_delta_bytes
        footprint["peak_used_bytes"] = peak_used_bytes
        footprint["peak_delta_bytes"] = peak_delta_bytes
        footprint["torch_allocated_post_load_gib"] = round(torch_post_load_b / (1024**3), 4)
        footprint["torch_peak_allocated_gib"] = round(torch_peak_b / (1024**3), 4)
        footprint["device_vram_before_gib"] = (
            round(used_before_bytes / (1024**3), 4) if used_before_bytes is not None else None
        )
        footprint["device_vram_post_load_gib"] = (
            round(post_load_used_bytes / (1024**3), 4) if post_load_used_bytes is not None else None
        )
        footprint["device_vram_post_load_delta_gib"] = (
            round(post_load_delta_bytes / (1024**3), 4) if post_load_delta_bytes is not None else None
        )
        footprint["device_vram_peak_gib"] = (
            round(peak_used_bytes / (1024**3), 4) if peak_used_bytes is not None else None
        )
        footprint["device_vram_peak_delta_gib"] = (
            round(peak_delta_bytes / (1024**3), 4) if peak_delta_bytes is not None else None
        )
        footprint["nvidia_smi_gpu_uuid"] = vram_mon.gpu_uuid
        footprint["nvidia_smi_peak_vram_gib"] = nvsmi_peak_gib
        footprint["utq_cuda_runtime_vram_gib"] = (
            round(native_rt.vram_bytes / (1024**3), 4) if native_rt is not None else None
        )
        footprint["peak_vram_gib"] = (
            footprint["device_vram_peak_gib"]
            or footprint["nvidia_smi_peak_vram_gib"]
            or footprint["torch_peak_allocated_gib"]
        )

        # Resolve effective provenance fields from args + validated teacher manifests
        first_manifest = next(iter(cached_manifests.values()), {})
        wt_manifest = cached_manifests.get("wikitext2", {})
        panel_manifest = next((m for tk, m in cached_manifests.items() if tk != "wikitext2"), {})
        eff_teacher = teacher_spec or first_manifest.get("teacher")
        eff_teacher_rev = teacher_revision if teacher_revision is not None else first_manifest.get("teacher_revision")
        eff_enable_thinking = (
            enable_thinking if enable_thinking is not None else panel_manifest.get("enable_thinking")
        )
        eff_add_bos = add_bos if add_bos is not None else wt_manifest.get("add_bos")
        total_dropped_empty = sum(
            int(m.get("dropped_empty_assistant_docs", 0)) for m in cached_manifests.values()
        )

        ple_utq_cfg = effective_utq_cfg if isinstance(effective_utq_cfg, dict) else None
        ple_dir = model_path if model_path.is_dir() else None
        source_ple_encoding, runtime_ple_dtype = detect_ple_precision(
            student_model,
            utq_cfg=ple_utq_cfg,
            model_dir=ple_dir,
        )
        active_ple_dtype = detect_active_ple_dtype(
            student_model,
            utq_cfg=ple_utq_cfg,
            model_dir=ple_dir,
        )
        rt_lib_sha: str | None = None
        if native_rt is not None:
            raw_rt_p = getattr(native_rt, "lib_path", None) or getattr(native_rt, "_lib_path", None)
            if raw_rt_p:
                rt_p = pathlib.Path(str(raw_rt_p))
                if rt_p.is_file():
                    rt_lib_sha = sha256_file(rt_p)
        engine_kind = "utq_hf_native" if native_rt is not None else "utq_hf_materialized"
        eval_identity = build_evaluation_identity(
            utq_cfg=ple_utq_cfg,
            active_ple_dtype=active_ple_dtype,
            source_ple_encoding=source_ple_encoding,
            runtime_ple_dtype=runtime_ple_dtype,
            teacher=eff_teacher,
            teacher_revision=eff_teacher_rev,
            cached_manifests=cached_manifests,
            track_reports=track_reports,
            utq_config_sha256=utq_config_sha,
            cuda_runtime_sha256=rt_lib_sha,
            engine_kind=engine_kind,
            fp32_lm_head=bool(fp32_lm_head),
            enable_thinking=eff_enable_thinking,
            add_bos=eff_add_bos,
        )

        resolved_arm = arm_name or (model_spec if is_hub_repo else (model_path.name if model_path.name else model_spec))
        report: dict[str, Any] = {
            "schema": SCHEMA_REPORT,
            "created_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "arm_name": resolved_arm,
            "engine_kind": engine_kind,
            "active_ple_dtype": active_ple_dtype,
            "source_ple_encoding": source_ple_encoding,
            "runtime_ple_dtype": runtime_ple_dtype,
            "evaluation_identity": eval_identity,
            "vision_quantization": eval_identity["vision_quantization"], "eval_scope": eval_identity["eval_scope"],
            "kl_precision": "fp64_unclamped",
            "clamped": False,
            "footprint": footprint,
            "metadata": {
                **({"teacher_logit_postproc": eval_identity["teacher_logit_postproc"]}
                   if "teacher_logit_postproc" in eval_identity else {}),
                "teacher": eff_teacher,
                "teacher_revision": eff_teacher_rev,
                "active_ple_dtype": active_ple_dtype,
                "source_ple_encoding": source_ple_encoding,
                "runtime_ple_dtype": runtime_ple_dtype,
                "cuda_runtime_sha256": rt_lib_sha,
                "max_len": int(max_len),
                "wikitext_n_ctx": int(wikitext_n_ctx),
                "max_docs": int(max_docs) if max_docs is not None else first_manifest.get("max_docs"),
                "enable_thinking": eff_enable_thinking,
                "add_bos": eff_add_bos,
                "fp32_lm_head": bool(fp32_lm_head),
                "fp32_lm_head_parity": fp32_head_active,
                "dropped_empty_assistant_docs": total_dropped_empty,
                "utq_linear_modules": mod_counts["utq_linear_modules"],
                "utq_moe_modules": mod_counts["utq_moe_modules"],
                "utq_embedding_modules": mod_counts["utq_embedding_modules"],
                "tied_lm_head_linear": mod_counts["tied_lm_head_linear"],
                "manifest_tensors_by_kind": mod_counts["manifest_tensors_by_kind"],
                "verified_utq_shards": verified_shards,
                "utq_config_sha256": utq_config_sha,
                "device": device,
                "n_bootstrap": n_bootstrap,
                "seed": seed,
                "versions": _collect_installed_versions(),
            },
            "elapsed_s": round(time.time() - t_start, 2),
            "tracks": track_reports,
        }
        if len(track_reports) == 1:
            sole_name, sole_data = next(iter(track_reports.items()))
            report["track"] = sole_name
            report["panel_sha256"] = sole_data["panel_sha256"]
            report["summary"] = sole_data["summary"]
            report["by_position_bucket"] = sole_data["by_position_bucket"]
            report["by_domain"] = sole_data["by_domain"]
            report["doc_stats"] = sole_data["doc_stats"]
        return report
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


__all__ = ["evaluate_utq_checkpoint"]
