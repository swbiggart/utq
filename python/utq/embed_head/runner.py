# SPDX-License-Identifier: Apache-2.0
"""Auxiliary shard writing, pruning, resume validation, and runner for `utq.embed_head`."""
from __future__ import annotations

import pathlib
import sys
import time
from typing import Any, Callable

from .._core.paths import is_regular_file_or_symlink as _is_file_or_link
from .._core.shard import (
    AuxShardProvenance,
    _scan_checkpoint_shard_keys,
    derive_aux_su_seed,
    tensor_weight_content_fingerprint,
)
from ..pack import (
    UTQ_BIT_ORDER,
    UTQ_FORMAT_VERSION,
    UTQ_MIN_READER_VERSION,
    UTQ_MUL_CONST,
    TensorWriteSpec,
    checkpoint_fingerprint,
    verify_lut_hashes,
    verify_utq_safetensors,
    write_aligned_safetensors_streaming,
)
from .plan import (
    DEFAULT_ROW_CHUNK,
    EMBED_SHARD_NAME,
    LM_HEAD_SHARD_NAME,
    EmbedHeadPlan,
    load_lm_head_fisher,
    load_lm_head_hessian,
    validate_embed_head_plan,
)
from .quantize import _quantize_2d_row_chunked


def prune_stale_aux_shards(
    out_dir: str | pathlib.Path,
    *,
    keep_embed: bool,
    keep_lm_head: bool,
) -> list[str]:
    """Remove stale unrequested `model-utq-embed*.safetensors` / `model-utq-lm_head.safetensors` shards."""
    odir = pathlib.Path(out_dir)
    if not odir.is_dir():
        return []
    candidates: list[str] = []
    if not keep_embed:
        candidates.extend((EMBED_SHARD_NAME, "model-utq-embed_tokens.safetensors"))
    if not keep_lm_head:
        candidates.append(LM_HEAD_SHARD_NAME)
    removed: list[str] = []
    for name in candidates:
        p = odir / name
        if _is_file_or_link(p):
            p.unlink()
            removed.append(name)
            print(f"utq: removed stale auxiliary shard {name} (flag omitted on rerun)", file=sys.stderr, flush=True)
    if removed:
        for pt in sorted(odir.glob("model-utq-passthrough*.safetensors")):
            if _is_file_or_link(pt):
                pt.unlink()
                removed.append(pt.name)
                print(
                    f"utq: removed stale {pt.name} after pruning auxiliary shard(s) "
                    "(re-run `utq finalize --base-dir` to rebuild complete checkpoint)",
                    file=sys.stderr,
                    flush=True,
                )
    return removed


def _aux_shard_matches_expected(
    shard_path: pathlib.Path,
    *,
    prefix: str,
    kind: str,
    orig_shape: tuple[int, int],
    rate_x2: int,
    cb_id: int,
    used_hessian: bool,
    hessian_fingerprint: str,
    block_ldl: int,
    damp: float,
    warm_steps: int,
    seed: int,
    row_chunk: int,
    model_dir_name: str,
    model_fingerprint: str,
    encoder_tag: str,
    weight_content_fp: str | None = None,
) -> bool:
    """Strict provenance check for safe `--resume` reuse of embed / lm_head shards."""
    prov = AuxShardProvenance(
        prefix=prefix,
        kind=kind,
        orig_shape=orig_shape,
        rate_x2=rate_x2,
        cb_id=cb_id,
        used_hessian=used_hessian,
        hessian_fingerprint=hessian_fingerprint,
        block_ldl=block_ldl,
        damp=damp,
        warm_steps=warm_steps,
        seed=seed,
        row_chunk=row_chunk,
        model_dir_name=model_dir_name,
        model_fingerprint=model_fingerprint,
        encoder_tag=encoder_tag,
        weight_content_fp=weight_content_fp,
    )
    return prov.matches_shard(shard_path, verify_fn=verify_utq_safetensors)


def _write_aux_shard(
    *,
    shard_path: pathlib.Path,
    role: str,
    prefix: str,
    kind: str,
    orig_shape: tuple[int, int],
    qres: Any,
    used_hessian: bool,
    hessian_mode: str,
    hessian_fp: str,
    block_ldl: int,
    damp: float,
    warm_steps: int,
    seed: int,
    row_chunk: int,
    model_name: str,
    model_fp: str,
    enc_tag: str,
    weight_content_fp: str | None = None,
) -> tuple[int, dict[str, Any]]:
    """Write a 16 KiB-aligned embed or lm_head shard and verify it strictly."""
    pad_N, pad_K = int(qres.padded_shape[0]), int(qres.padded_shape[1])
    rx2 = int(qres.rate_x2)
    tw_shape = (
        list(qres.trellis_i32.shape)
        if hasattr(qres.trellis_i32, "shape")
        else [pad_N // 32, pad_K // 8, 4 * rx2]
    )
    sr_shape = list(qres.s_row_eff_f32.shape) if hasattr(qres.s_row_eff_f32, "shape") else [pad_N]
    su_shape = list(qres.su_i32.shape) if hasattr(qres.su_i32, "shape") else [pad_K // 32]
    write_specs = [
        TensorWriteSpec(name=f"{prefix}.trellis", dtype="U32", shape=tw_shape, source=qres.trellis_i32),
        TensorWriteSpec(name=f"{prefix}.scales", dtype="F32", shape=sr_shape, source=qres.s_row_eff_f32),
        TensorWriteSpec(name=f"{prefix}.signs", dtype="U32", shape=su_shape, source=qres.su_i32),
    ]
    target_stat = {
        "prefix": prefix,
        "kind": kind,
        "orig_shape": [int(orig_shape[0]), int(orig_shape[1])],
        "padded_shape": list(qres.padded_shape),
        "bpw_x2": int(qres.rate_x2),
        "codebook_id": int(qres.cb_id),
        "snr_db": round(float(qres.snr_db), 3),
        "h_err_pct": round(float(qres.h_err_pct), 5),
        "tb_closed": int(qres.tb_closed),
        "tb_fallback": int(qres.tb_fallback),
        "used_hessian": bool(used_hessian),
        "hessian_mode": hessian_mode,
    }
    prov = AuxShardProvenance(
        prefix=prefix,
        kind=kind,
        orig_shape=orig_shape,
        rate_x2=int(qres.rate_x2),
        cb_id=int(qres.cb_id),
        used_hessian=used_hessian,
        hessian_fingerprint=hessian_fp,
        block_ldl=block_ldl,
        damp=damp,
        warm_steps=warm_steps,
        seed=seed,
        row_chunk=row_chunk,
        model_dir_name=model_name,
        model_fingerprint=model_fp,
        encoder_tag=enc_tag,
        weight_content_fp=weight_content_fp,
    )
    meta = prov.build_metadata(
        role=role,
        hessian_mode=hessian_mode,
        format_version=UTQ_FORMAT_VERSION,
        min_reader_version=UTQ_MIN_READER_VERSION,
        mul_const=UTQ_MUL_CONST,
        bit_order=UTQ_BIT_ORDER,
        target_stat=target_stat,
    )
    data_start = write_aligned_safetensors_streaming(shard_path, write_specs, metadata=meta)
    verify_utq_safetensors(shard_path, strict_utq=True, strict_align=True)
    return data_start, target_stat


def quantize_embed_and_lm_head(
    *,
    model_dir: str | pathlib.Path,
    out_dir: str | pathlib.Path,
    embed_rate: str | float | None = None,
    lm_head_rate: str | float | None = None,
    lm_head_hessian: str | pathlib.Path | None = None,
    lm_head_fisher: str | pathlib.Path | None = None,
    no_lm_head_fisher: bool = False,
    hessian_dir: str | pathlib.Path | None = None,
    cb_id: int | None = None,
    device_id: int = 0,
    damp: float = 1e-3,
    block_ldl: int = 8,
    warm_steps: int = 64,
    seed: int = 0x55545131,
    resume: bool = True,
    allow_no_hessian: bool = False,
    so_path: pathlib.Path | None = None,
    backend: str = "cuda",
    metal_dylib: pathlib.Path | None = None,
    metal_shader: pathlib.Path | None = None,
    encoder: Any | None = None,
    index: Any | None = None,
    model_fingerprint: str | None = None,
    encoder_tag: str | None = None,
    row_chunk: int = DEFAULT_ROW_CHUNK,
    plan: EmbedHeadPlan | None = None,
    _quantize_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Quantize `embed_tokens` and/or `lm_head` into 16 KiB-aligned `utq.v1` shards."""
    verify_lut_hashes()
    if row_chunk <= 0 or (row_chunk % 32) != 0:
        raise ValueError(f"row_chunk must be a positive multiple of 32, got {row_chunk}")
    mdir = pathlib.Path(model_dir)
    odir = pathlib.Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)

    if index is None:
        from ..adapters.base import SafetensorsIndex

        index = SafetensorsIndex(mdir)

    he_plan = plan or validate_embed_head_plan(
        model_dir=mdir,
        embed_rate=embed_rate,
        lm_head_rate=lm_head_rate,
        lm_head_hessian=lm_head_hessian,
        lm_head_fisher=lm_head_fisher,
        no_lm_head_fisher=no_lm_head_fisher,
        hessian_dir=hessian_dir,
        cb_id=cb_id,
        allow_no_hessian=allow_no_hessian,
        index=index,
        validate_hessian_contents=False if _quantize_fn is not None else None,
    )
    if he_plan.embed_prefix is None and he_plan.lm_head_prefix is None:
        return {}

    model_name = mdir.name
    model_fp = model_fingerprint if model_fingerprint is not None else checkpoint_fingerprint(mdir)
    if encoder_tag is None:
        if backend == "metal":
            from ..encode.metal import get_metal_encoder_source_tag

            enc_tag = get_metal_encoder_source_tag()
        else:
            from ..encode.cuda import get_encoder_source_tag

            enc_tag = get_encoder_source_tag()
    else:
        enc_tag = encoder_tag

    summary: dict[str, Any] = {}
    pending: list[dict[str, Any]] = []
    shard_map_cache = _scan_checkpoint_shard_keys(mdir)

    if he_plan.embed_prefix is not None:
        assert he_plan.embed_weight_key is not None and he_plan.embed_shape is not None
        assert he_plan.embed_rate_x2 is not None and he_plan.embed_cb_id is not None
        emb_shard = odir / EMBED_SHARD_NAME
        embed_wfp = tensor_weight_content_fingerprint(mdir, he_plan.embed_weight_key, shard_map_cache=shard_map_cache)
        if resume and emb_shard.is_file() and _aux_shard_matches_expected(
            emb_shard,
            prefix=he_plan.embed_prefix,
            kind="embedding",
            orig_shape=he_plan.embed_shape,
            rate_x2=he_plan.embed_rate_x2,
            cb_id=he_plan.embed_cb_id,
            used_hessian=False,
            hessian_fingerprint="none",
            block_ldl=0,
            damp=damp,
            warm_steps=warm_steps,
            seed=seed,
            row_chunk=row_chunk,
            model_dir_name=model_name,
            model_fingerprint=model_fp,
            encoder_tag=enc_tag,
            weight_content_fp=embed_wfp,
        ):
            summary["embed"] = {
                "shard": EMBED_SHARD_NAME,
                "prefix": he_plan.embed_prefix,
                "kind": "embedding",
                "orig_shape": list(he_plan.embed_shape),
                "bpw_x2": he_plan.embed_rate_x2,
                "codebook_id": he_plan.embed_cb_id,
                "resumed": True,
            }
        else:
            pending.append({
                "key": "embed",
                "role": "embed",
                "shard_path": emb_shard,
                "weight_key": he_plan.embed_weight_key,
                "prefix": he_plan.embed_prefix,
                "kind": "embedding",
                "orig_shape": he_plan.embed_shape,
                "bpw_x2": he_plan.embed_rate_x2,
                "codebook_id": he_plan.embed_cb_id,
                "hessian_path": None,
                "hessian_fp": "none",
                "hessian_mode": "identity",
                "block_ldl": 0,
                "weight_content_fp": embed_wfp,
            })

    if he_plan.lm_head_prefix is not None:
        assert he_plan.lm_head_weight_key is not None and he_plan.lm_head_shape is not None
        assert he_plan.lm_head_rate_x2 is not None and he_plan.lm_head_cb_id is not None
        head_shard = odir / LM_HEAD_SHARD_NAME
        used_h = he_plan.lm_head_hessian_path is not None
        head_wfp = tensor_weight_content_fingerprint(mdir, he_plan.lm_head_weight_key, shard_map_cache=shard_map_cache)
        if resume and head_shard.is_file() and _aux_shard_matches_expected(
            head_shard,
            prefix=he_plan.lm_head_prefix,
            kind="dense",
            orig_shape=he_plan.lm_head_shape,
            rate_x2=he_plan.lm_head_rate_x2,
            cb_id=he_plan.lm_head_cb_id,
            used_hessian=used_h,
            hessian_fingerprint=he_plan.lm_head_hessian_fp,
            block_ldl=block_ldl,
            damp=damp,
            warm_steps=warm_steps,
            seed=seed,
            row_chunk=row_chunk,
            model_dir_name=model_name,
            model_fingerprint=model_fp,
            encoder_tag=enc_tag,
            weight_content_fp=head_wfp,
        ):
            summary["lm_head"] = {
                "shard": LM_HEAD_SHARD_NAME,
                "prefix": he_plan.lm_head_prefix,
                "kind": "dense",
                "orig_shape": list(he_plan.lm_head_shape),
                "bpw_x2": he_plan.lm_head_rate_x2,
                "codebook_id": he_plan.lm_head_cb_id,
                "used_hessian": used_h,
                "hessian_fingerprint": he_plan.lm_head_hessian_fp,
                "resumed": True,
            }
        else:
            use_fisher = he_plan.lm_head_fisher_path is not None
            h_mode_lm = (
                ("pooled+fisher" if used_h else "fisher")
                if use_fisher
                else ("pooled" if used_h else "none")
            )
            pending.append({
                "key": "lm_head",
                "role": "lm_head",
                "shard_path": head_shard,
                "weight_key": he_plan.lm_head_weight_key,
                "prefix": he_plan.lm_head_prefix,
                "kind": "dense",
                "orig_shape": he_plan.lm_head_shape,
                "bpw_x2": he_plan.lm_head_rate_x2,
                "codebook_id": he_plan.lm_head_cb_id,
                "hessian_path": he_plan.lm_head_hessian_path,
                "hessian_fp": he_plan.lm_head_hessian_fp,
                "fisher_path": he_plan.lm_head_fisher_path,
                "hessian_mode": h_mode_lm,
                "block_ldl": block_ldl,
                "weight_content_fp": head_wfp,
            })

    if not pending:
        return summary

    def _run_items(enc_handle: Any) -> None:
        pkg = sys.modules.get("utq.embed_head")
        q_chunk_fn = (
            getattr(pkg, "_quantize_2d_row_chunked", _quantize_2d_row_chunked)
            if pkg is not None
            else _quantize_2d_row_chunked
        )
        for item in pending:
            t0 = time.time()
            orig_V, orig_D = item["orig_shape"]
            if _quantize_fn is not None:
                qres = _quantize_fn(item, enc_handle)
            else:
                import torch

                from ..encode.math_ops import make_rademacher_su, pad_up

                enc_dev = getattr(enc_handle, "torch_device", None)
                dev = torch.device(enc_dev) if enc_dev is not None else torch.device(f"cuda:{enc_handle.device_id}")
                W = index.load_dequant_f32(item["weight_key"])
                H = (
                    load_lm_head_hessian(item["hessian_path"], expected_dim=orig_D)
                    if item["hessian_path"] is not None
                    else None
                )
                extra_kw: dict[str, Any] = {}
                if item.get("fisher_path") is not None:
                    from ..encode.weighting import compute_unit_row_swt

                    fisher_f64 = load_lm_head_fisher(item["fisher_path"], expected_vocab=orig_V)
                    row_rms = torch.sqrt((W.float() ** 2).mean(dim=-1))
                    extra_kw["row_swt"] = compute_unit_row_swt(
                        fisher_f64,
                        row_rms,
                        pad_rows=pad_up(orig_V, 32),
                        floor_ratio=1e-4,
                        clamp_lo=0.05,
                        clamp_hi=20.0,
                    )
                    del fisher_f64, row_rms
                pad_K = pad_up(orig_D, 128)
                su_seed = derive_aux_su_seed(seed, item["prefix"])
                su_f32 = make_rademacher_su(pad_K, su_seed, device=dev)
                qres = q_chunk_fn(
                    enc_handle,
                    W,
                    H,
                    su_f32,
                    rate_x2=item["bpw_x2"],
                    cb_id=item["codebook_id"],
                    damp=damp,
                    block_ldl=item["block_ldl"] if item["block_ldl"] > 0 else block_ldl,
                    warm_steps=warm_steps,
                    row_chunk=row_chunk,
                    **extra_kw,
                )
                del W, H, su_f32, extra_kw

            used_h = item["hessian_path"] is not None
            data_start, tstat = _write_aux_shard(
                shard_path=item["shard_path"],
                role=item["role"],
                prefix=item["prefix"],
                kind=item["kind"],
                orig_shape=item["orig_shape"],
                qres=qres,
                used_hessian=used_h,
                hessian_mode=item["hessian_mode"],
                hessian_fp=item["hessian_fp"],
                block_ldl=item["block_ldl"],
                damp=damp,
                warm_steps=warm_steps,
                seed=seed,
                row_chunk=row_chunk,
                model_name=model_name,
                model_fp=model_fp,
                enc_tag=enc_tag,
                weight_content_fp=item.get("weight_content_fp"),
            )
            dt = time.time() - t0
            tot_cl, tot_fb = int(tstat["tb_closed"]), int(tstat["tb_fallback"])
            fb_pct = 100.0 * tot_fb / max(1, tot_cl + tot_fb)
            summary[item["key"]] = {
                "shard": item["shard_path"].name,
                "prefix": item["prefix"],
                "kind": item["kind"],
                "orig_shape": list(item["orig_shape"]),
                "data_start": data_start,
                "bpw_x2": item["bpw_x2"],
                "codebook_id": item["codebook_id"],
                "used_hessian": used_h,
                "hessian_mode": item["hessian_mode"],
                "hessian_fingerprint": item["hessian_fp"],
                "snr_db": tstat["snr_db"],
                "h_err_pct": tstat["h_err_pct"],
                "tb_fallback_pct": round(fb_pct, 4),
                "elapsed_s": round(dt, 2),
                "resumed": False,
            }
            print(
                f"utq: {item['key']} {item['prefix']} [{orig_V}x{orig_D}] "
                f"({0.5 * item['bpw_x2']:.1f}b cb={item['codebook_id']} H={item['hessian_mode']}) | "
                f"SNR={tstat['snr_db']:.2f} dB H_err={tstat['h_err_pct']:.4f}% fb={fb_pct:.2f}% | "
                f"{dt:.1f}s -> {item['shard_path'].name}",
                file=sys.stderr,
                flush=True,
            )

    if _quantize_fn is not None or encoder is not None:
        _run_items(encoder)
    elif backend == "metal":
        from ..encode.metal import UtqMetalEncoder, ensure_libutq_metal_enc

        resolved_dylib, resolved_shader = metal_dylib, metal_shader
        if resolved_dylib is None:
            resolved_dylib, resolved_shader = ensure_libutq_metal_enc()
        with UtqMetalEncoder(
            device_id=0, n_slots=0, dylib_path=resolved_dylib, shader_path=resolved_shader
        ) as enc_handle:
            _run_items(enc_handle)
    else:
        import torch

        from ..encode.cuda import UtqCudaEncoder, ensure_libutq_enc

        torch.cuda.set_device(device_id)
        resolved_so = so_path or ensure_libutq_enc(device_id=device_id)
        with UtqCudaEncoder(device_id=device_id, n_slots=0, so_path=resolved_so) as enc_handle:
            _run_items(enc_handle)

    return summary
