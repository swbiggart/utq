# SPDX-License-Identifier: Apache-2.0
"""End-to-end Hybrid `utq.v1` PV-Tuning orchestrator with Live Horizon TUI (`EncodeProgressTUI`)."""
from __future__ import annotations

import datetime as dt
import gc
import hashlib
import json
import os
import pathlib
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .._core.encode_tui import EncodeProgressTUI, StageSpec
from .._core.paths import assert_contained_file, read_safetensors_header, write_json_atomic
from .._core.target_coverage import check_routes
from ..calibrate.discovery import _find_decoder_layers
from ..calibrate.stream import _extract_cpu_only_suffixes, _path_matches_suffix
from ..decode import load_utq_shard_dequant
from ..pack import verify_utq_dir
from ._teacher_cache import (
    _MAX_TEACHER_LOGITS_CACHE_BYTES,
    _estimate_logits_cache_bytes,
    _load_cached_teacher_topk,
    _save_cached_teacher_topk,
    _teacher_logits_cache_key,
)
from .config import PVTuningConfig, apply_deterministic_mode, pv_engine_source_hash
from .shard_write import (
    PVGuardError,
    apply_scale_multipliers_to_shard,
    assert_out_dir_writable,
    assert_paths_disjoint,
    copy_non_layer_checkpoint_files,
    copy_untouched_layer_shards,
    install_utq_weights_into_student_model,
    patch_passthrough_shards,
    promote_stage_dir_atomic,
    refresh_utq_config_after_pv,
    scan_proj_meta_header_only,
    sha256_file,
)
from .stage1_core import run_stage1_block_pv
from .stage1_discrete import BatchedDiscreteProjector, DiscreteProjector
from .stage2_e2e_kl import cache_teacher_topk_logits, run_stage2_e2e_kl


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(frozen=True)
class LoadedPVRuntime:
    """Loaded teacher model, calibration docs, and optional lazy-layer/PLE handles."""

    model: Any
    layers_mod: Any
    layer_pfx: str
    cal_docs: list[Any]
    corp_sha: str
    ple_mod: Any | None = None
    lazy_loader: Any | None = None


LoadedPvRuntime = LoadedPVRuntime


def make_pv_horizon_tui(
    *,
    mode: str,
    n_layers: int = 0,
    s2_steps: int = 0,
    backend: str = "",
    no_tui: bool = False,
    quiet: bool = False,
    progress_jsonl: pathlib.Path | str | None = None,
    stream: Any = None,
    width: int | None = None,
) -> EncodeProgressTUI:
    """Create a Horizon `EncodeProgressTUI` tailored for `utq tune` (`run`/`stage1`/`stage2`/`build-corpus`/`gate`)."""
    stages: list[StageSpec] = []
    layer_ids: list[int] = []
    if mode == "build-corpus":
        stages.append(StageSpec("corpus", "Build Corpus", total=5, unit="domains"))
    elif mode == "gate":
        stages.append(StageSpec("gate", "3-Way Gate", total=3, unit="splits"))
    else:
        if mode in ("stage1", "run"):
            stages.append(StageSpec("stage1", "Stage-1 PV", total=max(0, int(n_layers)), unit="layers"))
            layer_ids = list(range(max(0, int(n_layers))))
        if mode in ("stage2", "run"):
            stages.append(StageSpec("stage2", "Stage-2 E2E KL", total=max(0, int(s2_steps)), unit="steps"))
        stages.append(StageSpec("verify", "Verify & Promote", total=0, unit=""))
    return EncodeProgressTUI(
        title=f"utq tune {mode}",
        subtitle="Hybrid PV-Tuning",
        backend=backend,
        stages=stages,
        layer_ids=layer_ids,
        no_tui=no_tui,
        quiet=quiet,
        progress_jsonl=progress_jsonl,
        stream=stream,
        width=width,
    )


def _pack_uniform_cal_docs(
    docs: list[Any], *, target_docs: int, seq_len: int, sep_id: int | None
) -> list[Any]:
    """Pack mixed-length `[1, L]` docs into uniform `[1, seq_len]` sequences for full batching."""
    import torch

    if len(docs) < 2 or int(seq_len) <= 0:
        return docs[:target_docs]
    tgt, slen = int(target_docs), int(seq_len)
    if len({int(d.shape[1]) for d in docs if getattr(d, "ndim", 0) == 2}) <= 1:
        return docs[:tgt]
    packed: list[Any] = []
    buf: list[int] = []
    for d in docs:
        if getattr(d, "ndim", 0) != 2 or int(d.shape[0]) != 1:
            continue
        cur_len = int(d.shape[1])
        if cur_len == slen:
            packed.append(d)
        elif cur_len < slen:
            if buf and sep_id is not None:
                buf.append(int(sep_id))
            buf.extend(d[0].tolist())
            while len(buf) >= slen and len(packed) < tgt:
                packed.append(torch.tensor([buf[:slen]], dtype=torch.long))
                buf = buf[slen:]
        if len(packed) >= tgt:
            break
    return packed[:tgt] if len(packed) >= 2 else docs[:tgt]


def default_teacher_runtime_loader(
    base_model: str,
    corpus_path: str,
    *,
    cal_docs: int,
    cal_len: int,
    trust_remote_code: bool = False,
    lazy_layers: bool = True,
    cal_shuffle_seed: int = 42,
) -> LoadedPVRuntime:
    """Load BF16 teacher model (lazy mmap/streaming for local safetensors dirs) and tokenized PV corpus."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from ..calibrate.data import load_calibration_tokens

    base_p = pathlib.Path(base_model).expanduser()
    ple_mod: Any | None = None
    lazy_loader: Any | None = None
    if lazy_layers and base_p.is_dir() and any(base_p.glob("*.safetensors")):
        from ._lazy_teacher import load_bf16_model_lazy

        tokenizer, model, ple_mod = load_bf16_model_lazy(
            base_p, device="cpu", trust_remote_code=trust_remote_code, lazy_layers=True
        )
        lazy_loader = getattr(model, "_utq_lazy_layer_loader", None)
    else:
        tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=trust_remote_code)
        model = AutoModelForCausalLM.from_pretrained(
            base_model, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, trust_remote_code=trust_remote_code
        )
        model.eval()
    try:
        layer_pfx, layers_mod = _find_decoder_layers(model)
        corp_p = pathlib.Path(corpus_path)
        corp_sha = sha256_file(corp_p)
        docs = load_calibration_tokens(
            corp_p, tokenizer, n_docs=int(cal_docs), seq_len=int(cal_len),
            shuffle_seed=int(cal_shuffle_seed), strict_count=False,
        )
        if not docs:
            raise RuntimeError(f"No calibration documents could be loaded from {corpus_path}")
        if len(docs) >= 2 and len({int(d.shape[1]) for d in docs if getattr(d, "ndim", 0) == 2}) > 1:
            pool_n = min(max(int(cal_docs) * 4, int(cal_docs)), 16384)
            pool_docs = load_calibration_tokens(
                corp_p, tokenizer, n_docs=pool_n, seq_len=int(cal_len),
                shuffle_seed=int(cal_shuffle_seed), strict_count=False,
            )
            docs = _pack_uniform_cal_docs(
                list(pool_docs), target_docs=int(cal_docs), seq_len=int(cal_len),
                sep_id=getattr(tokenizer, "eos_token_id", None),
            )
        return LoadedPVRuntime(
            model=model, layers_mod=layers_mod, layer_pfx=layer_pfx,
            cal_docs=list(docs), corp_sha=corp_sha, ple_mod=ple_mod, lazy_loader=lazy_loader,
        )
    except Exception:
        if callable(close_fn := getattr(ple_mod, "close", None)):
            close_fn()
        raise


def build_pv_plan(
    *,
    subcommand: str,
    checkpoint: str | pathlib.Path,
    base_model: str | pathlib.Path,
    corpus: str | pathlib.Path,
    out_dir: str | pathlib.Path,
    config: PVTuningConfig,
    cal_docs: int,
    cal_len: int,
    overwrite: bool = False,
    dry_run: bool = False,
    output_guard: Callable[[str | pathlib.Path, str], pathlib.Path] | None = None,
    teacher_logits_cache: str | pathlib.Path | None = None,
    progress_jsonl: str | pathlib.Path | None = None,
) -> dict[str, Any]:
    """Validate path guards and build a deterministic PV-Tuning execution plan."""
    out_p = output_guard(out_dir, "--out-dir") if output_guard is not None else pathlib.Path(out_dir).expanduser()
    ckpt_p = pathlib.Path(checkpoint).expanduser()
    manifest = assert_contained_file(ckpt_p, "utq_config.json", "PV-Tuning")
    if manifest:
        check_routes(json.loads(manifest.read_text(encoding="utf-8")).get("tensors", {}), pv=True)
    base_p = pathlib.Path(base_model).expanduser()
    corp_p = pathlib.Path(corpus).expanduser()

    assert_paths_disjoint(ckpt_p, out_p, src_context="--checkpoint", dst_context="--out-dir")
    assert_paths_disjoint(base_p, out_p, src_context="--base-model", dst_context="--out-dir")
    assert_paths_disjoint(corp_p, out_p, src_context="--corpus", dst_context="--out-dir")
    if teacher_logits_cache is not None:
        assert_paths_disjoint(
            pathlib.Path(teacher_logits_cache).expanduser(), out_p,
            src_context="--teacher-logits-cache", dst_context="--out-dir",
        )
    if progress_jsonl is not None:
        prog_p = pathlib.Path(progress_jsonl).expanduser()
        for label, target in (
            ("--checkpoint", ckpt_p),
            ("--base-model", base_p),
            ("--corpus", corp_p),
            ("--out-dir", out_p),
        ):
            assert_paths_disjoint(prog_p, target, src_context="--progress-jsonl", dst_context=label)
        if teacher_logits_cache is not None:
            assert_paths_disjoint(
                prog_p, pathlib.Path(teacher_logits_cache).expanduser(),
                src_context="--progress-jsonl", dst_context="--teacher-logits-cache",
            )

    return {
        "ok": True,
        "cmd": subcommand,
        "dry_run": bool(dry_run),
        "checkpoint": str(ckpt_p),
        "checkpoint_exists": ckpt_p.is_dir(),
        "base_model": str(base_p),
        "corpus": str(corp_p),
        "out_dir": str(out_p),
        "overwrite": bool(overwrite),
        "cal_docs": int(cal_docs),
        "cal_len": int(cal_len),
        "verify_utq_dir_strict": True,
        "config": config.to_dict(),
        "guards": {"src_dst_disjoint": True, "atomic_stage_and_verify": True},
        "provenance": {"pv_engine_source_hash": pv_engine_source_hash(), "planned_utc": _utc_now_iso()},
    }


def _make_lazy_evict_callback(rt: LoadedPVRuntime) -> Callable[[int, Any], None] | None:
    if rt.lazy_loader is None:
        return None
    import torch
    import torch.nn as nn

    cpu_only_sfx = _extract_cpu_only_suffixes(rt.model)
    layer_mod_ids = {id(rt.layers_mod)} | {id(sub) for lm in rt.layers_mod for sub in lm.modules()}
    p_counts: dict[int, int] = {}
    for lm in rt.layers_mod:
        seen: set[int] = set()
        for p in lm.parameters():
            if p is not None and id(p) not in seen:
                seen.add(id(p))
                p_counts[id(p)] = p_counts.get(id(p), 0) + 1
    shared_pids = {pid for pid, cnt in p_counts.items() if cnt >= 2}
    for sub in rt.model.modules():
        if id(sub) not in layer_mod_ids:
            for p in sub._parameters.values():
                if p is not None:
                    shared_pids.add(id(p))

    def _evict(lid: int, lmod: Any) -> None:
        ev_fn = getattr(rt.lazy_loader, "evict_layer", None)
        if callable(ev_fn):
            ev_fn(lid, lmod)
            return
        l_pfx = f"{rt.layer_pfx}.{lid}"
        with torch.no_grad():
            for rel_m, submod in lmod.named_modules():
                mf = f"{l_pfx}.{rel_m}" if rel_m else l_pfx
                if cpu_only_sfx and _path_matches_suffix(mf, cpu_only_sfx):
                    continue
                for pn, p in list(submod._parameters.items()):
                    if p is None or p.device.type == "meta" or id(p) in shared_pids:
                        continue
                    if cpu_only_sfx and _path_matches_suffix(f"{mf}.{pn}", cpu_only_sfx):
                        continue
                    submod._parameters[pn] = nn.Parameter(
                        torch.empty(p.shape, dtype=p.dtype, device="meta"), requires_grad=False
                    )

    return _evict


def run_pv_pipeline(
    *,
    mode: str,
    checkpoint: str | pathlib.Path,
    base_model: str | pathlib.Path,
    corpus: str | pathlib.Path,
    out_dir: str | pathlib.Path,
    config: PVTuningConfig,
    cal_docs: int = 32,
    cal_len: int = 1024,
    overwrite: bool = False,
    trust_remote_code: bool = False,
    runtime_loader: Callable[..., LoadedPVRuntime] | None = None,
    discrete_projector: DiscreteProjector | None = None,
    batched_discrete_projector: BatchedDiscreteProjector | None = None,
    stage_post_hook: Callable[[pathlib.Path], None] | None = None,
    output_guard: Callable[[str | pathlib.Path, str], pathlib.Path] | None = None,
    teacher_logits_cache: str | pathlib.Path | None = None,
    no_tui: bool = False,
    quiet: bool = False,
    progress_jsonl: pathlib.Path | str | None = None,
    tui: EncodeProgressTUI | None = None,
) -> dict[str, Any]:
    """Execute `stage1`, `stage2`, or `run` (Stage 1 + Stage 2) with atomic staging, rollback, and strict verify."""
    if mode not in ("stage1", "stage2", "run"):
        raise ValueError(f"Unsupported PV pipeline mode={mode!r}")
    if mode == "stage1" and bool(config.skip_stage1):
        raise ValueError("Cannot combine mode='stage1' with skip_stage1=True")
    eff_mode = "stage2" if (mode == "run" and bool(config.skip_stage1)) else mode

    plan = build_pv_plan(
        subcommand=eff_mode, checkpoint=checkpoint, base_model=base_model, corpus=corpus, out_dir=out_dir,
        config=config, cal_docs=cal_docs, cal_len=cal_len, overwrite=overwrite, dry_run=False,
        output_guard=output_guard, teacher_logits_cache=teacher_logits_cache, progress_jsonl=progress_jsonl,
    )
    src_ckpt, out_p = pathlib.Path(plan["checkpoint"]), pathlib.Path(plan["out_dir"])
    assert_out_dir_writable(out_p, overwrite=overwrite)
    if not src_ckpt.is_dir():
        raise FileNotFoundError(f"Source UTQ checkpoint directory not found: {src_ckpt}")

    import torch

    apply_deterministic_mode(config.seed, deterministic=config.deterministic)
    t0 = time.time()
    loader = runtime_loader if runtime_loader is not None else default_teacher_runtime_loader
    rt = loader(
        str(base_model), str(corpus), cal_docs=int(cal_docs), cal_len=int(cal_len),
        trust_remote_code=bool(trust_remote_code), lazy_layers=bool(config.stage1.lazy_layers),
        cal_shuffle_seed=int(config.seed),
    )

    n_layers = len(rt.layers_mod)
    n_use = n_layers if config.max_layers is None else min(n_layers, int(config.max_layers))
    owns_tui = tui is None
    active_tui = tui if tui is not None else make_pv_horizon_tui(
        mode=eff_mode, n_layers=n_use, s2_steps=config.stage2.steps, backend=config.device,
        no_tui=no_tui, quiet=quiet, progress_jsonl=progress_jsonl,
    )

    stage_dir = out_p.with_name(f".{out_p.name}.stage.{os.getpid()}.{time.time_ns()}")
    emitted_layer_shas: dict[str, str] = {}
    extra_utq_shas: dict[str, str] = {}
    all_aux_updates: dict[str, Any] = {}
    stage1_summary: dict[str, Any] | None = None
    stage2_summary: dict[str, Any] | None = None
    proj_meta_by_layer: dict[int, dict[str, dict[str, Any]]] | None = None
    pv_sig = hashlib.sha256(f"pv:{eff_mode}:{plan['provenance']['pv_engine_source_hash']}:{rt.corp_sha}".encode()).hexdigest()[:16]
    run_ok = False

    try:
        # Validate once before any layer work. Stage 2 consumes the same split and CPU tensors.
        if eff_mode in ("stage2", "run"):
            if len(rt.cal_docs) < 2:
                raise ValueError(f"Stage-2 requires at least 2 calibration docs, got {len(rt.cal_docs)}")
            n_val = max(1, min(len(rt.cal_docs) - 1, int(round(len(rt.cal_docs) * 0.2))))
            tr_b, va_b = list(rt.cal_docs[: len(rt.cal_docs) - n_val]), list(rt.cal_docs[len(rt.cal_docs) - n_val :])
            if config.stage2.top_k_logits is not None:
                cache_k = int(config.stage2.top_k_logits)
            else:
                model_vocab = getattr(getattr(rt.model, "config", None), "vocab_size", None)
                if not isinstance(model_vocab, int) or model_vocab < 1:
                    raise ValueError("top_k_logits=None requires integer model.config.vocab_size")
                cache_k = int(model_vocab)
            all_batches = [*tr_b, *va_b]
            est_bytes = _estimate_logits_cache_bytes(all_batches, cache_k)
            if est_bytes > _MAX_TEACHER_LOGITS_CACHE_BYTES:
                raise ValueError(
                    f"Estimated Stage-2 teacher logits cache size ({est_bytes / (1 << 30):.2f} GiB) exceeds "
                    f"{_MAX_TEACHER_LOGITS_CACHE_BYTES / (1 << 30):.1f} GiB cap for top_k={cache_k}; "
                    "use --s2-top-k-logits 64 or 128."
                )
            cache_p = pathlib.Path(teacher_logits_cache).expanduser() if teacher_logits_cache is not None else None
            cache_key = (
                _teacher_logits_cache_key(
                    base_model, rt.corp_sha, len(rt.cal_docs), int(cal_len), int(config.seed), cache_k, n_use,
                    batches=all_batches, teacher_model=rt.model,
                )
                if cache_p is not None else None
            )
            if cache_p is not None and cache_p.exists():
                if not cache_p.is_file():
                    raise PVGuardError(f"Teacher logits cache must be a file: {cache_p}")
                if cache_key is None:
                    raise PVGuardError(
                        "Cannot validate existing teacher logits cache without pinned teacher weights; "
                        "remove --teacher-logits-cache or use a pinned local copy."
                    )
            raw_vsz = getattr(getattr(rt.model, "config", None), "vocab_size", None)
            exp_vsz = (
                int(raw_vsz)
                if isinstance(raw_vsz, int) and not isinstance(raw_vsz, bool) and raw_vsz > 0
                else None
            )
            all_topk = (
                _load_cached_teacher_topk(
                    cache_p, cache_key, len(all_batches), overwrite=overwrite,
                    max_bytes=_MAX_TEACHER_LOGITS_CACHE_BYTES, expected_batches=all_batches,
                    expected_top_k=cache_k, expected_vocab_size=exp_vsz,
                )
                if (cache_p is not None and cache_key is not None) else None
            )

        copy_non_layer_checkpoint_files(src_ckpt, stage_dir)

        if eff_mode in ("stage1", "run"):
            active_tui.start_stage("stage1", total=n_use, detail=f"scope={config.stage1.discrete_scope}")

            def _load_student_weights(lid: int, _lmod: Any) -> dict[str, Any]:
                sp = src_ckpt / f"model-utq-L{lid:03d}.safetensors"
                if not sp.is_file():
                    return {}
                marker = f".layers.{lid}."
                return {
                    (k.split(marker, 1)[1] if marker in k else k): v
                    for k, v in load_utq_shard_dequant(sp, device="cpu", out_dtype=torch.float32).items()
                }

            def _after_s1_layer(lid: int, _lmod: Any, lres: Any) -> None:
                sp, dp = src_ckpt / f"model-utq-L{lid:03d}.safetensors", stage_dir / f"model-utq-L{lid:03d}.safetensors"
                if sp.is_file():
                    emitted_layer_shas[str(lid)] = apply_scale_multipliers_to_shard(
                        src_shard=sp, dst_shard=dp, scale_multipliers=lres.scale_multipliers,
                        discrete_payloads=lres.discrete_payloads, pv_sig=pv_sig,
                        corp_sig=rt.corp_sha[:16], mode_tag="pv_stage1",
                    )
                all_aux_updates.update(lres.aux_param_updates)

            proj_meta_by_layer = scan_proj_meta_header_only(src_ckpt, n_use)
            s1_res = run_stage1_block_pv(
                teacher_model=rt.model, cal_docs=rt.cal_docs, config=config.stage1, device=config.device,
                max_layers=config.max_layers, student_weights_by_layer=_load_student_weights,
                discrete_projector=discrete_projector, batched_discrete_projector=batched_discrete_projector,
                before_layer=(rt.lazy_loader.materialize_layer if rt.lazy_loader is not None else None),
                after_layer=_after_s1_layer, evict_layer=_make_lazy_evict_callback(rt),
                proj_meta_by_layer=proj_meta_by_layer, tui=active_tui,
            )
            stage1_summary = s1_res.to_summary_dict()
            accepted = stage1_summary["total_discrete_accepted"]
            attempted = stage1_summary["total_discrete_attempted"]
            active_tui.finish_stage("stage1", ok=True, detail=f"disc {accepted}/{attempted}")

        if eff_mode in ("stage2", "run"):
            active_tui.start_stage("stage2", total=int(config.stage2.steps), detail="caching teacher top-K")
            s2_src_dir = stage_dir if eff_mode == "run" else src_ckpt
            copy_untouched_layer_shards(src_ckpt, stage_dir, {int(k) for k in emitted_layer_shas})
            if all_topk is None:
                all_topk = cache_teacher_topk_logits(
                    rt.model, all_batches, top_k=cache_k, device=config.device,
                    lazy_loader=rt.lazy_loader, micro_batch_size=int(config.stage2.micro_batch_size),
                )
                if cache_p is not None and cache_key is not None:
                    _save_cached_teacher_topk(cache_p, cache_key, all_topk)
            if proj_meta_by_layer is None:
                proj_meta_by_layer = scan_proj_meta_header_only(s2_src_dir, n_use)
            install_utq_weights_into_student_model(
                rt.model, s2_src_dir, max_layers=config.max_layers,
                lazy_loader=rt.lazy_loader, aux_param_updates=(all_aux_updates if eff_mode == "run" else None),
                device=(config.device if not config.stage2.offload_frozen_layers else "cpu"),
                cpu_only_suffixes=_extract_cpu_only_suffixes(rt.model),
            )
            s2_res = run_stage2_e2e_kl(
                student_model=rt.model, teacher_model=None,
                cached_train_topk=all_topk[: len(tr_b)], cached_val_topk=all_topk[len(tr_b) :],
                train_batches=tr_b, val_batches=va_b, config=config.stage2, device=config.device,
                max_layers=config.max_layers, proj_meta_by_layer=proj_meta_by_layer,
                compressed_checkpoint_dir=(s2_src_dir if config.compressed_resident else None),
                tui=active_tui,
            )
            stage2_summary = s2_res.to_summary_dict()
            all_aux_updates.update(s2_res.updated_aux_params)
            for lid in range(n_use):
                s_in = (stage_dir if eff_mode == "run" else src_ckpt) / f"model-utq-L{lid:03d}.safetensors"
                s_out = stage_dir / f"model-utq-L{lid:03d}.safetensors"
                if not s_in.is_file():
                    continue
                l_mults = {
                    k: v for k, v in s2_res.updated_scale_multipliers.items()
                    if (k == f"layers.{lid}" or k.startswith(f"layers.{lid}.") or f".layers.{lid}." in k)
                }
                if l_mults or eff_mode == "stage2":
                    emitted_layer_shas[str(lid)] = apply_scale_multipliers_to_shard(
                        src_shard=s_in, dst_shard=s_out, scale_multipliers=l_mults, discrete_payloads=None,
                        pv_sig=f"{pv_sig}_s2", corp_sig=rt.corp_sha[:16],
                        mode_tag="pv_stage2" if eff_mode == "stage2" else "pv_hybrid",
                    )
            for mk, sname in (("lm_head", "model-utq-lm_head.safetensors"), ("embed_tokens", "model-utq-embed.safetensors")):
                ep = stage_dir / sname
                if mk not in s2_res.updated_scale_multipliers or not ep.is_file():
                    continue
                eh_hdr, _, _ = read_safetensors_header(ep)
                spfx = [k.removesuffix(".scales") for k in eh_hdr if k != "__metadata__" and k.endswith(".scales")]
                if spfx:
                    extra_utq_shas[sname] = apply_scale_multipliers_to_shard(
                        src_shard=ep, dst_shard=ep, scale_multipliers={spfx[0]: s2_res.updated_scale_multipliers[mk]},
                        discrete_payloads=None, pv_sig=f"{pv_sig}_s2_{mk}", corp_sig=rt.corp_sha[:16],
                        mode_tag="pv_stage2" if eff_mode == "stage2" else "pv_hybrid",
                    )
            del all_topk
            gc.collect()
            active_tui.finish_stage("stage2", ok=True, detail=f"kl {s2_res.initial_val_kl:.4f}->{s2_res.best_val_kl:.4f}")

        active_tui.start_stage("verify", detail="verifying shards & promoting")
        copy_untouched_layer_shards(src_ckpt, stage_dir, {int(k) for k in emitted_layer_shas})
        pt_shas = patch_passthrough_shards(stage_dir, all_aux_updates)
        refresh_utq_config_after_pv(stage_dir, emitted_layer_shas, updated_passthrough_shas=pt_shas, updated_extra_utq_shas=extra_utq_shas or None)
        write_json_atomic(
            stage_dir / "pv_tuning_manifest.json",
            {
                "schema_version": "utq.pv_tuning.v1", "mode": eff_mode, "requested_mode": mode, "created_utc": _utc_now_iso(),
                "pv_engine_source_hash": plan["provenance"]["pv_engine_source_hash"],
                "corpus_sha256": rt.corp_sha, "config": config.to_dict(),
                "emitted_layer_shas": dict(sorted(emitted_layer_shas.items())),
                "updated_passthrough_shas": pt_shas, "stage1": stage1_summary, "stage2": stage2_summary,
            },
        )
        if stage_post_hook is not None:
            stage_post_hook(stage_dir)
        if not (stage_dir / "utq_config.json").is_file():
            raise PVGuardError(f"Refusing to promote PV-tuned checkpoint missing utq_config.json: {stage_dir}")
        verify_info = verify_utq_dir(stage_dir, strict_utq=True, strict_align=True, verify_hashes=True)
        promote_stage_dir_atomic(stage_dir, out_p, overwrite=overwrite)
        active_tui.finish_stage("verify", ok=True, detail="verified & promoted")
        run_ok = True
    finally:
        if owns_tui:
            active_tui.close(ok=run_ok)
        if callable(close_fn := getattr(rt.ple_mod, "close", None)):
            try:
                close_fn()
            except Exception:
                pass
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)

    return {
        **plan, "dry_run": False, "layers_emitted": len(emitted_layer_shas),
        "verified": verify_info is not None, "stage1": stage1_summary, "stage2": stage2_summary,
        "elapsed_s": round(time.time() - t0, 3),
    }


__all__ = [
    "LoadedPVRuntime",
    "LoadedPvRuntime",
    "PVGuardError",
    "build_pv_plan",
    "default_teacher_runtime_loader",
    "make_pv_horizon_tui",
    "run_pv_pipeline",
]
