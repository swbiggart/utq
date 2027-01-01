# SPDX-License-Identifier: Apache-2.0
"""Bind NF4 and signed INT8 PLE N-gram tables before loading dense tensors.

`UTQ_MLX_RESIDENT_PLE` selects the storage mode: `auto` (default) keeps the table resident in unified
memory on Macs with `>= 48 GiB` when it fits the Metal working set, `1` forces resident, and `0` keeps
the demand-paged `np.memmap` SSD view.
"""
from __future__ import annotations

import json
import pathlib
import re
import subprocess
import sys
from typing import Any

from .._core.env import env_str
from .._core.paths import assert_contained_file, read_safetensors_header
from ..pack.constants import UTQ_PLE_FEATURES
from ._state import _pkg
from .aux_quant import _get_offloaded_nf4_ngram_embedding_cls, _get_resident_nf4_ngram_embedding_cls

RESIDENT_PLE_AUTO_MIN_BYTES = 48 * 1024**3
_RESIDENT_PLE_HEADROOM_BYTES = 8 * 1024**3
_SWAP_USED_RX = re.compile(r"\bused\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*([KMGTP]?B?)(?=\s|,|$)", re.IGNORECASE)
_LAYER = r"^(?:(?:model\.)?language_model\.(?:model\.)?|model\.)?layers\.(\d+)\.ple\.ple_embedding\.ngram_embedding"
_SHARD_W_RX = re.compile(_LAYER + r"\.shard_(\d+)\.weight$")
_SHARD_S_RX = re.compile(_LAYER + r"\.shard_(\d+)\.weight_scale$")
_UNSHARDED_W_RX = re.compile(_LAYER + r"\.weight$")
_UNSHARDED_S_RX = re.compile(_LAYER + r"\.weight_scale$")

_Entry = tuple[str, pathlib.Path, dict[str, Any], int]


def _macos_swap_used_bytes() -> int | None:
    if sys.platform != "darwin":
        return 0
    try:
        proc = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True, timeout=2)
        if proc.returncode != 0:
            return None
        m = _SWAP_USED_RX.search(proc.stdout)
        if not m:
            return None
        val = float(m.group(1))
        unit = (m.group(2) or "").upper()
        scale_map = {
            "B": 1, "K": 1024, "KB": 1024, "M": 1024**2, "MB": 1024**2,
            "G": 1024**3, "GB": 1024**3, "T": 1024**4, "TB": 1024**4,
        }
        if unit not in scale_map:
            return None
        return int(val * scale_map[unit])
    except Exception:
        return None


def resident_ple_mode() -> str:
    """Return the validated `UTQ_MLX_RESIDENT_PLE` mode (`auto`, `1`, or `0`)."""
    raw = (env_str("UTQ_MLX_RESIDENT_PLE") or "auto").lower()
    if raw in ("1", "true", "yes", "on"):
        return "1"
    if raw in ("0", "false", "no", "off"):
        return "0"
    if raw == "auto":
        return "auto"
    raise ValueError(f"Invalid UTQ_MLX_RESIDENT_PLE={raw!r} (expected auto, 1, or 0)")


def want_resident_ple(
    mode: str,
    table_bytes: int,
    device_info: dict[str, Any],
    active_bytes: int,
    *,
    extra_required_bytes: int = 0,
    swap_used_bytes: int | None = None,
) -> bool:
    """Decide resident vs mmap grouped PLE storage, failing closed on swap probe failure or OOM."""
    if mode == "0":
        return False
    mem = int(device_info.get("memory_size") or 0)
    budget = int(device_info.get("max_recommended_working_set_size") or mem)
    swap = _macos_swap_used_bytes() if swap_used_bytes is None else int(swap_used_bytes)
    needed = int(table_bytes) + int(active_bytes) + int(extra_required_bytes) + _RESIDENT_PLE_HEADROOM_BYTES
    if mode == "1":
        if swap is None:
            raise MemoryError("UTQ_MLX_RESIDENT_PLE=1 refused: unable to verify macOS swap usage == 0")
        if swap > 0:
            raise MemoryError(
                f"UTQ_MLX_RESIDENT_PLE=1 refused: non-zero macOS swap ({swap / 1024**2:.1f} MiB); "
                "use UTQ_MLX_RESIDENT_PLE=0 for mmap SSD mode."
            )
        if budget > 0 and needed > budget:
            raise MemoryError(
                f"UTQ_MLX_RESIDENT_PLE=1 refused: estimated {needed / 1024**3:.2f} GiB exceeds "
                f"working set {budget / 1024**3:.2f} GiB; use UTQ_MLX_RESIDENT_PLE=0."
            )
        return True
    return mem >= RESIDENT_PLE_AUTO_MIN_BYTES and swap == 0 and needed <= budget


def _ple_ngram_modules(model: Any) -> dict[int, Any]:
    from .ple_fp8 import _find_model_layers

    out: dict[int, Any] = {}
    for layer_idx, layer in enumerate(_find_model_layers(model)):
        ple = getattr(layer, "ple", None)
        ngram = getattr(getattr(ple, "ple_embedding", None), "ngram_embedding", None)
        if ngram is not None and isinstance(getattr(ngram, "shards", None), list) and ngram.shards:
            out[layer_idx] = ngram
    return out


def _scan_grouped_ple(
    shard_paths: list[pathlib.Path], wire: str,
) -> tuple[dict[pathlib.Path, list[str]], dict[int, dict[int, _Entry]], dict[int, dict[int, _Entry]],
           dict[int, _Entry], dict[int, _Entry]]:
    file_keys: dict[pathlib.Path, list[str]] = {}
    sh_w: dict[int, dict[int, _Entry]] = {}
    sh_s: dict[int, dict[int, _Entry]] = {}
    un_w: dict[int, _Entry] = {}
    un_s: dict[int, _Entry] = {}
    for sp in shard_paths:
        if not sp.is_file():
            continue
        hdr, payload_off, _ = read_safetensors_header(sp)
        keys = [k for k in hdr if k != "__metadata__"]
        file_keys[sp] = keys
        for k in keys:
            tinfo = hdr[k]
            if not isinstance(tinfo, dict):
                continue
            entry = (k, sp, tinfo, payload_off)
            matches = tinfo.get("dtype") == wire
            if (m := _SHARD_W_RX.match(k)) is not None:
                if matches:
                    grp = sh_w.setdefault(int(m.group(1)), {})
                    if int(m.group(2)) in grp:
                        raise ValueError(f"Duplicate {wire} PLE shard {m.group(2)} on layer {m.group(1)}")
                    grp[int(m.group(2))] = entry
            elif (m := _SHARD_S_RX.match(k)) is not None:
                sgrp = sh_s.setdefault(int(m.group(1)), {})
                if int(m.group(2)) in sgrp:
                    raise ValueError(f"Duplicate {wire} PLE scale shard {m.group(2)} on layer {m.group(1)}")
                sgrp[int(m.group(2))] = entry
            elif (m := _UNSHARDED_W_RX.match(k)) is not None:
                if matches:
                    lid = int(m.group(1))
                    if lid in un_w:
                        raise ValueError(f"Duplicate unsharded {wire} PLE weight on layer {lid}")
                    un_w[lid] = entry
            elif (m := _UNSHARDED_S_RX.match(k)) is not None:
                lid = int(m.group(1))
                if lid in un_s:
                    raise ValueError(f"Duplicate unsharded {wire} PLE scale on layer {lid}")
                un_s[lid] = entry
    return file_keys, sh_w, sh_s, un_w, un_s


def _span_bytes(tinfo: dict[str, Any]) -> int:
    offs = tinfo.get("data_offsets") or [0, 0]
    return int(offs[1]) - int(offs[0])


def prepare_mlx_nf4_ple(
    model: Any, shard_paths: list[pathlib.Path], *, out_dtype: Any = None, extra_required_bytes: int = 0,
) -> tuple[set[pathlib.Path], set[str], dict[str, Any]]:
    """Bind NF4 PLE tables before dense weight loading."""
    return _prepare_grouped_ple(
        model, shard_paths, int8=False, offloaded=_get_offloaded_nf4_ngram_embedding_cls,
        resident_cls=_get_resident_nf4_ngram_embedding_cls, out_dtype=out_dtype,
        extra_required_bytes=extra_required_bytes,
    )


def _prepare_grouped_ple(
    model: Any,
    shard_paths: list[pathlib.Path],
    *,
    int8: bool,
    offloaded: Any,
    resident_cls: Any,
    out_dtype: Any = None,
    extra_required_bytes: int = 0,
) -> tuple[set[pathlib.Path], set[str], dict[str, Any]]:
    """Bind validated rows with the same residency and swap limits for either encoding."""
    wire, divisor, fmt = ("I8", 1, "int8") if int8 else ("U8", 2, "nf4")
    stat_key = f"{fmt}_ple_layers"
    stats: dict[str, Any] = {stat_key: 0, "resident": False, "table_bytes": 0}
    ple_layers = _ple_ngram_modules(model)
    if not ple_layers or not shard_paths:
        return set(), set(), stats
    file_keys, sh_w, sh_s, un_w, un_s = _scan_grouped_ple(shard_paths, wire)
    layer_ids = sorted((set(sh_w) | set(un_w)) & set(ple_layers))
    if not layer_ids:
        return set(), set(), stats

    plan: list[tuple[Any, int, _Entry, _Entry, int, int]] = []
    handled: set[str] = set()
    table_bytes = 0
    for lid in layer_ids:
        ngram = ple_layers[lid]
        n_shards = len(ngram.shards)
        if lid in sh_w and lid in un_w:
            raise ValueError(f"{wire} PLE layer {lid} mixes sharded and unsharded tables")
        if lid in sh_w:
            grp, sgrp = sh_w[lid], sh_s.get(lid, {})
            if lid in un_s:
                raise ValueError(f"{wire} sharded PLE layer {lid} has competing unsharded weight_scale")
            if set(grp) != set(range(n_shards)) or set(sgrp) != set(range(n_shards)):
                raise ValueError(
                    f"Incomplete or extra {wire} PLE weight/scale shards on layer {lid} "
                    f"(expected 0..{n_shards - 1})"
                )
            for sidx in range(n_shards):
                exp_rows, exp_d = (int(d) for d in ngram.shards[sidx].weight.shape)
                got = [int(d) for d in grp[sidx][2].get("shape") or []]
                expected = [exp_rows, exp_d // divisor]
                if got != expected:
                    raise ValueError(f"{wire} PLE shard {grp[sidx][0]!r} shape {got} != skeleton {expected}")
                plan.append((ngram, sidx, grp[sidx], sgrp[sidx], 0, exp_rows))
                handled.update((grp[sidx][0], sgrp[sidx][0]))
                table_bytes += _span_bytes(grp[sidx][2]) + _span_bytes(sgrp[sidx][2])
        else:
            if sh_s.get(lid):
                raise ValueError(f"{wire} unsharded PLE layer {lid} has competing per-shard weight_scale(s)")
            w_ent, s_ent = un_w[lid], un_s.get(lid)
            if s_ent is None:
                raise ValueError(f"{wire} PLE tensor {w_ent[0]!r} missing companion weight_scale")
            row_off = 0
            for sidx in range(n_shards):
                exp_rows, exp_d = (int(d) for d in ngram.shards[sidx].weight.shape)
                if int(w_ent[2]["shape"][1]) * divisor != exp_d:
                    raise ValueError(f"{wire} PLE tensor {w_ent[0]!r} width != skeleton D={exp_d}")
                plan.append((ngram, sidx, w_ent, s_ent, row_off, exp_rows))
                row_off += exp_rows
            if row_off != int(w_ent[2]["shape"][0]):
                raise ValueError(f"{wire} PLE tensor {w_ent[0]!r} rows {w_ent[2]['shape'][0]} != skeleton {row_off}")
            handled.update((w_ent[0], s_ent[0]))
            table_bytes += _span_bytes(w_ent[2]) + _span_bytes(s_ent[2])

    mx, _ = _pkg()._require_mlx()
    mode = resident_ple_mode()
    resident = want_resident_ple(
        mode, table_bytes, dict(mx.device_info()), int(mx.get_active_memory()),
        extra_required_bytes=extra_required_bytes,
    )
    off_cls = offloaded()
    mmap_views: list[tuple[Any, int, Any, int]] = []
    for ngram, sidx, w_ent, s_ent, row_off, n_rows in plan:
        view = off_cls(
            w_ent[1], w_ent[2], w_ent[3], s_ent[1], s_ent[2], s_ent[3],
            row_offset=row_off, num_rows=n_rows, out_dtype=out_dtype,
        )
        mmap_views.append((ngram, sidx, view, n_rows))

    final_views: list[tuple[Any, int, Any]] = []
    fused_targets: list[tuple[Any, Any]] = []
    if resident:
        import numpy as np

        res_cls = resident_cls()
        dev_info = dict(mx.device_info())
        ws_budget = int(dev_info.get("max_recommended_working_set_size") or 0)
        active_now = int(mx.get_active_memory())
        can_budget_fused = ws_budget > 0 and (
            active_now + 2 * table_bytes + _RESIDENT_PLE_HEADROOM_BYTES <= ws_budget
        )
        by_ngram: dict[int, list[tuple[Any, int, Any, int]]] = {}
        for item in mmap_views:
            by_ngram.setdefault(id(item[0]), []).append(item)
        w_all = s_all = fview = rview = None
        try:
            for items in by_ngram.values():
                items.sort(key=lambda t: t[1])
                ngram = items[0][0]
                n_exp = len(getattr(ngram, "shards", ()))
                exp_offsets = [0]
                for t in items:
                    exp_offsets.append(exp_offsets[-1] + t[3])
                raw_offsets = getattr(ngram, "shard_offsets", None)
                offsets_ok = (
                    raw_offsets is not None
                    and len(raw_offsets) == len(exp_offsets)
                    and tuple(int(x) for x in raw_offsets) == tuple(exp_offsets)
                )
                can_fuse = (
                    can_budget_fused
                    and offsets_ok
                    and hasattr(ngram, "weight_scale")
                    and n_exp > 0
                    and [t[1] for t in items] == list(range(n_exp))
                )
                if can_fuse:
                    total_rows = exp_offsets[-1]
                    w_cols = items[0][2].dims // divisor
                    s_cols = items[0][2].dims // 64
                    w_all = np.empty((total_rows, w_cols), dtype=np.int8 if int8 else np.uint8)
                    s_all = np.empty((total_rows, s_cols), dtype=np.float16)
                    pos = 0
                    for _ng, _sidx, view, n_rows in items:
                        packed_np, scales_np = view.read_rows(0, n_rows)
                        w_all[pos : pos + n_rows] = packed_np
                        s_all[pos : pos + n_rows] = scales_np.view("<f2")
                        pos += n_rows
                    fview = res_cls(mx.array(w_all), mx.array(s_all), out_dtype=out_dtype)
                    w_all = s_all = None
                    mx.eval(fview._packed, fview._scales)
                    fused_targets.append((ngram, fview))
                    fview = None
                    for ng, sidx, view, _n_rows in items:
                        final_views.append((ng, sidx, view))
                else:
                    for ng, sidx, view, n_rows in items:
                        packed_np, scales_np = view.read_rows(0, n_rows)
                        rview = res_cls(mx.array(packed_np), mx.array(scales_np.view("<f2")), out_dtype=out_dtype)
                        del packed_np, scales_np
                        final_views.append((ng, sidx, rview))
                        rview = None
            if hasattr(mx, "synchronize"):
                mx.synchronize()
            mx.clear_cache()
        except Exception as exc:
            w_all = s_all = fview = rview = None
            final_views.clear()
            fused_targets.clear()
            mx.clear_cache()
            if mode == "1":
                if isinstance(exc, MemoryError):
                    raise
                raise MemoryError(f"UTQ_MLX_RESIDENT_PLE=1 allocation failed: {exc}") from exc
            resident = False
    if not resident:
        final_views = [(ngram, sidx, view) for ngram, sidx, view, _ in mmap_views]
    for ngram, sidx, view in final_views:
        ngram.shards[sidx] = view
    for ngram, fview in fused_targets:
        ngram.fused = fview

    skip_files = {sp for sp, keys in file_keys.items() if keys and all(k in handled for k in keys)}
    stats.update({stat_key: len(layer_ids), "resident": resident, "table_bytes": table_bytes})
    object.__setattr__(model, f"_utq_{fmt}_ple_stats", dict(stats))
    return skip_files, handled, stats


def instantiate_vlm_skeleton_for_ple(
    model_class: Any,
    model_config: Any,
    cfg: dict[str, Any],
    mdir: pathlib.Path,
) -> Any:
    """Build a VLM skeleton without letting oMLX mmap probe grouped PLE weights before binding."""
    text_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else {}
    qcfg = cfg.get("quantization_config") if isinstance(cfg.get("quantization_config"), dict) else {}
    reqs = qcfg.get("required_features") or ()
    is_grouped = (
        cfg.get("ple_embedding_dtype") in UTQ_PLE_FEATURES
        or text_cfg.get("ple_embedding_dtype") in UTQ_PLE_FEATURES
        or any(f in reqs for f in UTQ_PLE_FEATURES.values())
    )
    if not is_grouped:
        ucfg_p = assert_contained_file(mdir, "utq_config.json", "instantiate_vlm_skeleton_for_ple")
        if ucfg_p is not None:
            try:
                ucfg = json.loads(ucfg_p.read_text(encoding="utf-8"))
                is_grouped = (
                    ucfg.get("ple_embedding_dtype") in UTQ_PLE_FEATURES
                    or any(f in (ucfg.get("required_features") or ()) for f in UTQ_PLE_FEATURES.values())
                )
            except (OSError, ValueError):
                pass
    if not is_grouped:
        return model_class.Model(model_config)
    model_mod = str(getattr(getattr(model_class, "Model", None), "__module__", "") or "")
    mod_name = str(getattr(model_class, "__name__", "") or "")
    candidates = [
        model_mod.rsplit(".", 1)[0] if "." in model_mod else "",
        str(getattr(model_class, "__package__", "") or ""),
        mod_name.rsplit(".", 1)[0] if "." in mod_name else "",
    ]
    lang_mod = next(
        (sys.modules.get(f"{p}.language") for p in candidates if p and f"{p}.language" in sys.modules),
        None,
    )
    prev_mode = getattr(lang_mod, "_PLE_RUNTIME_MODE", None) if lang_mod is not None else None
    if prev_mode != "mmap":
        return model_class.Model(model_config)
    lang_mod._PLE_RUNTIME_MODE = "memory"
    try:
        return model_class.Model(model_config)
    finally:
        lang_mod._PLE_RUNTIME_MODE = prev_mode


__all__ = [
    "RESIDENT_PLE_AUTO_MIN_BYTES",
    "instantiate_vlm_skeleton_for_ple",
    "prepare_mlx_nf4_ple",
    "resident_ple_mode",
    "want_resident_ple",
]
