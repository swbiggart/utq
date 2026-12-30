# SPDX-License-Identifier: Apache-2.0
"""Atomic `utq.v1` shard writeback, header-only metadata scan, and directory staging/promotion."""
from __future__ import annotations

import json
import os
import pathlib
import re
import shutil
import time
from collections.abc import Callable, Mapping
from types import SimpleNamespace
from typing import Any

from .._core.paths import assert_safe_output_dir, read_safetensors_header, same_dir_path
from ..decode import unpack_signs_u32
from ..pack import UTQ_ALIGN, TensorWriteSpec, write_aligned_safetensors_streaming
from ..pack.verify_per_expert import read_per_expert_tables
from ._corpus_io import sha256_file
from ._manifest_io import (
    install_utq_weights_into_student_model,
    patch_passthrough_shards,
    refresh_utq_config_after_pv,
    resolve_shard_key_optional,
)
from ._seq_compat import _try_import_sequential

_LAYER_SHARD_RE = re.compile(r"^model-utq-L(\d+)\.safetensors$")


class PVGuardError(ValueError):
    """Raised when a mandatory output-path or safety guard is violated."""


PvGuardError = PVGuardError


def assert_paths_disjoint(
    src_path: str | pathlib.Path,
    dst_path: str | pathlib.Path,
    *,
    src_context: str = "--checkpoint",
    dst_context: str = "--out-dir",
) -> None:
    """Reject any overlap when `dst_path` resolves to `src_path` or an ancestor/descendant of it."""
    src_p, dst_p = pathlib.Path(src_path).expanduser(), pathlib.Path(dst_path).expanduser()
    src_res, dst_res = src_p.resolve(strict=False), dst_p.resolve(strict=False)
    if same_dir_path(src_p, dst_p) or dst_res == src_res or src_res in dst_res.parents or dst_res in src_res.parents:
        raise PVGuardError(
            f"Refusing overlapping source/output paths: {dst_context}={str(dst_path)!r} "
            f"(resolved={dst_res}) overlaps {src_context}={str(src_path)!r} (resolved={src_res})."
        )


def assert_out_dir_writable(
    out_dir: str | pathlib.Path, *, overwrite: bool = False, context: str = "--out-dir"
) -> pathlib.Path:
    """Reject root/symlink/non-dir targets and non-empty existing directories unless `overwrite=True`."""
    p = pathlib.Path(out_dir).expanduser()
    if not p.name:
        raise PVGuardError(f"Refusing {context}={str(out_dir)!r}: root path is not a valid output directory.")
    if p.exists() and not p.is_dir():
        raise PVGuardError(f"Refusing {context}={str(out_dir)!r}: target exists and is not a directory.")
    if p.exists() and any(p.iterdir()) and not overwrite:
        raise PVGuardError(f"Refusing to overwrite non-empty {context}={str(out_dir)!r} without --overwrite.")
    try:
        assert_safe_output_dir(p if p.exists() else p.parent, f"pv_tuning({context})")
    except ValueError as exc:
        raise PVGuardError(str(exc)) from exc
    return p


def promote_stage_dir_atomic(
    stage_dir: pathlib.Path, out_dir: pathlib.Path, *, overwrite: bool = False, context: str = "--out-dir"
) -> None:
    """Atomically replace `out_dir` with `stage_dir`, preserving existing `out_dir` via sibling backup on failure."""
    stage_p = pathlib.Path(stage_dir).expanduser()
    out_p = assert_out_dir_writable(out_dir, overwrite=overwrite, context=context)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    backup_dir: pathlib.Path | None = None
    if out_p.exists():
        backup_dir = out_p.with_name(f"{out_p.name}.bak.{os.getpid()}.{time.time_ns()}")
        while backup_dir.exists():
            backup_dir = out_p.with_name(f"{out_p.name}.bak.{os.getpid()}.{time.time_ns()}")
        os.rename(out_p, backup_dir)
    try:
        os.replace(stage_p, out_p)
    except BaseException:
        if backup_dir is not None and backup_dir.exists() and not out_p.exists():
            os.rename(backup_dir, out_p)
        raise
    if backup_dir is not None and backup_dir.exists():
        shutil.rmtree(backup_dir)


def copy_non_layer_checkpoint_files(src_dir: pathlib.Path, dst_dir: pathlib.Path) -> list[str]:
    copied: list[str] = []
    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in sorted(src_dir.iterdir()):
        if item.is_file() and not _LAYER_SHARD_RE.fullmatch(item.name) and item.name != "utq_stats.json":
            dst_p = dst_dir / item.name
            if item.name.startswith("ple-donor-") and item.name.endswith(".safetensors"):
                try:
                    os.link(item.resolve(strict=True), dst_p)
                except OSError:
                    shutil.copy2(item, dst_p)
            else:
                shutil.copy2(item, dst_p)
            copied.append(item.name)
    return copied


def copy_untouched_layer_shards(src_dir: pathlib.Path, dst_dir: pathlib.Path, emitted_lids: set[int]) -> list[str]:
    copied: list[str] = []
    if not src_dir.is_dir():
        return copied
    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in sorted(src_dir.glob("model-utq-L*.safetensors")):
        if not item.is_file():
            continue
        m = _LAYER_SHARD_RE.fullmatch(item.name)
        if m is None or int(m.group(1)) in emitted_lids:
            continue
        dst_p = dst_dir / item.name
        if not dst_p.exists():
            shutil.copy2(item, dst_p)
            copied.append(item.name)
    return copied


def load_shard_signs_su_f32(shard_path: pathlib.Path, signs_key: str, *, device: str = "cpu") -> Any:
    import torch
    from safetensors import safe_open

    with torch.no_grad():
        with safe_open(str(shard_path), framework="pt", device="cpu") as fh:
            signs_u32 = fh.get_tensor(signs_key)
        return unpack_signs_u32(signs_u32.detach(), torch.device(device)).contiguous()


def scan_shard_proj_meta_header_only(shard_path: pathlib.Path) -> dict[str, dict[str, Any]]:
    """Header-only scan of a `utq.v1` layer shard producing `(rate_x2, codebook_id, lazy su_f32, per-expert tables)`."""
    hdr, data_start, _fsize = read_safetensors_header(shard_path)
    meta_m = {str(k): str(v) for k, v in (hdr.get("__metadata__") or {}).items()}
    rate_map = json.loads(meta_m.get("bpw_x2_map_json", "{}"))
    cb_map = json.loads(meta_m.get("codebook_map_json", "{}"))
    signs_aliases = json.loads(meta_m.get("signs_alias_json", "{}"))
    def_rate = int(meta_m["bpw_x2"]) if "bpw_x2" in meta_m else None
    def_cb = int(meta_m["codebook_id"]) if "codebook_id" in meta_m else None
    tensor_keys = {k for k in hdr if k != "__metadata__"}
    lmeta: dict[str, dict[str, Any]] = {}
    for k in sorted(tensor_keys):
        if not k.endswith(".scales"):
            continue
        pfx = k.removesuffix(".scales")
        su_k = f"{pfx}.signs" if f"{pfx}.signs" in tensor_keys else str(signs_aliases.get(pfx, ""))
        if not su_k or su_k not in tensor_keys:
            raise KeyError(f"Missing .signs tensor for {pfx!r} in {shard_path}")

        def _make_lazy_su(_sp: pathlib.Path = shard_path, _sk: str = su_k) -> Callable[[], Any]:
            return lambda: load_shard_signs_su_f32(_sp, _sk, device="cpu")

        entry: dict[str, Any] = {
            "rate_x2": int(rate_map[pfx]) if pfx in rate_map else def_rate,
            "codebook_id": int(cb_map[pfx]) if pfx in cb_map else def_cb,
            "signs_key": su_k, "shard_path": str(shard_path), "su_f32": _make_lazy_su(),
        }
        if f"{pfx}.trellis_flat" in tensor_keys:
            rates, cbs = read_per_expert_tables(shard_path, hdr, data_start, pfx)
            entry["expert_bpw_x2"] = rates
            entry["expert_codebook_id"] = cbs
        lmeta[pfx] = entry
    return lmeta


def scan_proj_meta_header_only(ckpt_dir: pathlib.Path, n_layers: int) -> dict[int, dict[str, dict[str, Any]]]:
    return {
        lid: scan_shard_proj_meta_header_only(sp)
        for lid in range(int(n_layers))
        if (sp := ckpt_dir / f"model-utq-L{lid:03d}.safetensors").is_file()
    }


def _fallback_write_patched_shard(
    src_shard: pathlib.Path, dst_shard: pathlib.Path, *,
    scale_updates: Mapping[str, Any], dense_updates: Mapping[str, Any],
    moe_expert_updates: Mapping[tuple[str, int], Any], heal_meta: Mapping[str, str],
) -> None:
    import numpy as np
    import torch
    from safetensors import safe_open

    hdr, data_start, _ = read_safetensors_header(src_shard)
    meta = {str(k): str(v) for k, v in (hdr.get("__metadata__") or {}).items()}
    meta.update({str(k): str(v) for k, v in heal_meta.items()})

    specs: list[TensorWriteSpec] = []
    with safe_open(str(src_shard), framework="pt", device="cpu") as fh:
        for tname, tinfo in hdr.items():
            if tname == "__metadata__" or not isinstance(tinfo, dict):
                continue
            dtype_s = str(tinfo["dtype"])
            if tname.endswith(".scales"):
                pfx = tname.removesuffix(".scales")
                if pfx in dense_updates:
                    arr = dense_updates[pfx].s_row_eff_f32.detach().to(device="cpu", dtype=torch.float32).contiguous()
                    specs.append(TensorWriteSpec(tname, "F32", [int(d) for d in arr.shape], arr))
                    continue
                t = fh.get_tensor(tname)
                if pfx in scale_updates:
                    t = scale_updates[pfx].detach().to(device="cpu", dtype=torch.float32).contiguous()
                for (m_pfx, e_i), q_upd in moe_expert_updates.items():
                    if m_pfx == pfx:
                        t = t.clone()
                        t[e_i].copy_(q_upd.s_row_eff_f32.detach().to(device="cpu", dtype=t.dtype).reshape(-1)[: int(t.shape[1])])
                specs.append(TensorWriteSpec(tname, dtype_s, [int(d) for d in t.shape], t))
            elif tname.endswith(".trellis") and tname.removesuffix(".trellis") in dense_updates:
                tr = dense_updates[tname.removesuffix(".trellis")].trellis_i32.detach().to(device="cpu").contiguous()
                specs.append(TensorWriteSpec(tname, "U32", [int(d) for d in tr.shape], tr.numpy().view(np.uint32)))
            elif tname.endswith(".trellis_flat") and any(m_pfx == tname.removesuffix(".trellis_flat") for m_pfx, _ in moe_expert_updates):
                pfx = tname.removesuffix(".trellis_flat")
                flat_np = fh.get_tensor(tname).numpy().view(np.uint32).copy()
                sc_sh = hdr[f"{pfx}.scales"]["shape"]
                su_k = f"{pfx}.signs" if f"{pfx}.signs" in hdr else json.loads(meta.get("signs_alias_json", "{}")).get(pfx, "")
                k_dim = int(hdr[su_k]["shape"][-1]) * 32
                n_rt, n_cb = int(sc_sh[1]) // 32, k_dim // 8
                rates, _cbs = read_per_expert_tables(src_shard, hdr, data_start, pfx)
                offs, cur = [], 0
                for r in rates:
                    offs.append((cur, n_rt * n_cb * 4 * int(r)))
                    cur += n_rt * n_cb * 4 * int(r)
                for (m_pfx, e_i), q_upd in moe_expert_updates.items():
                    if m_pfx == pfx:
                        o0, sz = offs[e_i]
                        flat_np[o0 : o0 + sz] = q_upd.trellis_i32.detach().cpu().numpy().view(np.uint32).reshape(-1)
                specs.append(TensorWriteSpec(tname, "U32", [int(flat_np.shape[0])], flat_np))
            else:
                t = fh.get_tensor(tname)
                specs.append(TensorWriteSpec(tname, dtype_s, [int(d) for d in t.shape], t))
    tmp_p = dst_shard.with_name(f".{dst_shard.name}.pv.{os.getpid()}.tmp")
    try:
        write_aligned_safetensors_streaming(tmp_p, specs, metadata=meta, align=UTQ_ALIGN)
        os.replace(tmp_p, dst_shard)
    except Exception:
        tmp_p.unlink(missing_ok=True)
        raise


def apply_scale_multipliers_to_shard(
    *, src_shard: pathlib.Path, dst_shard: pathlib.Path, scale_multipliers: Mapping[str, Any],
    discrete_payloads: Mapping[str, Any] | None, pv_sig: str, corp_sig: str, mode_tag: str,
) -> str:
    """Apply Stage-1/Stage-2 scale multipliers and optional discrete updates atomically to a shard."""
    import torch
    from safetensors import safe_open

    hdr, _, _ = read_safetensors_header(src_shard)
    meta = {str(k): str(v) for k, v in (hdr.get("__metadata__") or {}).items()}
    orig_shapes = json.loads(meta.get("orig_shapes_json", "{}"))
    rect_prefixes = {k.removesuffix(".trellis") for k in hdr if k != "__metadata__" and k.endswith(".trellis")}
    scales_map: dict[str, Any] = {}
    with safe_open(str(src_shard), framework="pt", device="cpu") as fh:
        for k in hdr:
            if k != "__metadata__" and k.endswith(".scales"):
                scales_map[k.removesuffix(".scales")] = fh.get_tensor(k)

    expanded: dict[str, Any] = {}
    for raw_k, mult in scale_multipliers.items():
        if raw_k.endswith(".gate_up_proj") and mult.ndim == 2:
            base, inter = raw_k.removesuffix(".gate_up_proj"), int(mult.shape[1]) // 2
            expanded[f"{base}.gate_proj"] = mult[:, :inter].contiguous()
            expanded[f"{base}.up_proj"] = mult[:, inter:].contiguous()
        else:
            expanded[raw_k] = mult

    scale_updates, resolved_mults = {}, {}
    for raw_pfx, mult_t in expanded.items():
        spfx = resolve_shard_key_optional(scales_map, raw_pfx)
        if spfx is None:
            continue
        base_sc = scales_map[spfx].detach().clone().to(dtype=torch.float32)
        m_f32 = mult_t.detach().to(device="cpu", dtype=torch.float32)
        resolved_mults[spfx] = m_f32
        if base_sc.ndim == 1:
            orig_n = int(orig_shapes[spfx][0]) if spfx in orig_shapes else int(base_sc.shape[0])
            n_use = min(orig_n, int(m_f32.numel()))
            base_sc[:n_use].mul_(m_f32.reshape(-1)[:n_use])
            if int(base_sc.shape[0]) > orig_n:
                base_sc[orig_n:].zero_()
        elif base_sc.ndim == 2:
            orig_n = int(orig_shapes[spfx][-2]) if spfx in orig_shapes else int(base_sc.shape[1])
            e_use, n_use = min(int(base_sc.shape[0]), int(m_f32.shape[0])), min(orig_n, int(m_f32.shape[1]))
            base_sc[:e_use, :n_use].mul_(m_f32[:e_use, :n_use])
            if int(base_sc.shape[1]) > orig_n:
                base_sc[:, orig_n:].zero_()
        scale_updates[spfx] = base_sc

    dense_updates, moe_expert_updates = {}, {}
    if discrete_payloads:
        for raw_lbl, res in discrete_payloads.items():
            qres = getattr(res, "qres", None)
            if qres is None or not hasattr(qres, "trellis_i32"):
                continue
            lbl_s = str(raw_lbl)
            if lbl_s.endswith("]") and "[" in lbl_s:
                base_pfx, idx_s = lbl_s[:-1].rsplit("[", 1)
                if not idx_s.isdigit():
                    continue
                e_idx = int(idx_s)
                cpfx = resolve_shard_key_optional(scales_map, base_pfx)
                if cpfx is None:
                    continue
                q_upd = qres
                if cpfx in resolved_mults and resolved_mults[cpfx].ndim == 2 and e_idx < int(resolved_mults[cpfx].shape[0]):
                    orig_n = int(orig_shapes[cpfx][-2]) if cpfx in orig_shapes else int(qres.s_row_eff_f32.shape[-1])
                    eff_sc = qres.s_row_eff_f32.detach().to(device="cpu", dtype=torch.float32).clone()
                    n_use = min(orig_n, int(resolved_mults[cpfx].shape[1]), int(eff_sc.numel()))
                    eff_sc[:n_use].mul_(resolved_mults[cpfx][e_idx, :n_use])
                    if int(eff_sc.shape[0]) > orig_n:
                        eff_sc[orig_n:].zero_()
                    q_upd = SimpleNamespace(
                        trellis_i32=qres.trellis_i32, s_row_eff_f32=eff_sc.contiguous(), su_i32=qres.su_i32,
                        rate_x2=qres.rate_x2, cb_id=qres.cb_id,
                        orig_shape=getattr(qres, "orig_shape", None), padded_shape=getattr(qres, "padded_shape", None),
                    )
                moe_expert_updates[(cpfx, e_idx)] = q_upd
            elif int(qres.trellis_i32.ndim) == 3:
                cpfx = resolve_shard_key_optional(scales_map, lbl_s)
                if cpfx is not None and cpfx in rect_prefixes:
                    q_upd = qres
                    if cpfx in resolved_mults:
                        m_vec = resolved_mults[cpfx].reshape(-1)
                        orig_n = int(orig_shapes[cpfx][0]) if cpfx in orig_shapes else int(qres.s_row_eff_f32.shape[0])
                        eff_sc = qres.s_row_eff_f32.detach().to(device="cpu", dtype=torch.float32).clone()
                        n_use = min(orig_n, int(m_vec.numel()), int(eff_sc.numel()))
                        eff_sc[:n_use].mul_(m_vec[:n_use])
                        if int(eff_sc.shape[0]) > orig_n:
                            eff_sc[orig_n:].zero_()
                        q_upd = SimpleNamespace(
                            trellis_i32=qres.trellis_i32, s_row_eff_f32=eff_sc.contiguous(), su_i32=qres.su_i32,
                            rate_x2=qres.rate_x2, cb_id=qres.cb_id,
                            orig_shape=qres.orig_shape, padded_shape=qres.padded_shape,
                        )
                    dense_updates[cpfx] = q_upd
                    scale_updates.pop(cpfx, None)

    heal_meta = {"utq_heal_mode": mode_tag, "utq_heal_sig": pv_sig, "utq_heal_cal_sig": corp_sig}
    seq = _try_import_sequential()
    if seq is not None and hasattr(seq, "write_healed_shard_atomic"):
        seq.write_healed_shard_atomic(
            src_shard, dst_shard, scale_updates=scale_updates,
            dense_tensor_updates=dense_updates or None, moe_expert_updates=moe_expert_updates or None,
            heal_meta=heal_meta,
        )
    else:
        _fallback_write_patched_shard(
            src_shard, dst_shard, scale_updates=scale_updates,
            dense_updates=dense_updates, moe_expert_updates=moe_expert_updates, heal_meta=heal_meta,
        )
    return sha256_file(dst_shard)


__all__ = [
    "PVGuardError",
    "PvGuardError",
    "apply_scale_multipliers_to_shard",
    "assert_out_dir_writable",
    "assert_paths_disjoint",
    "copy_non_layer_checkpoint_files",
    "copy_untouched_layer_shards",
    "install_utq_weights_into_student_model",
    "load_shard_signs_su_f32",
    "patch_passthrough_shards",
    "promote_stage_dir_atomic",
    "refresh_utq_config_after_pv",
    "resolve_shard_key_optional",
    "scan_proj_meta_header_only",
    "scan_shard_proj_meta_header_only",
    "sha256_file",
]
