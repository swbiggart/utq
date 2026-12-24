# SPDX-License-Identifier: Apache-2.0
"""Per-expert & per-projection source checkpoint stats emission (`utq.stats.v1`)."""
from __future__ import annotations

import json
import math
import pathlib
import re
import struct
from typing import Any

from .._core.compat import shard_compat_fingerprint
from .._core.paths import read_safetensors_header, write_json_atomic
from ..pack import (
    UTQ_STATS_SCHEMA,
    encode_f16_b64,
)
from ._rate_compat import (
    validate_stats_doc_compat as validate_stats_doc,
    verify_shard_compat as verify_utq_safetensors,
)

_LAYER_SHARD_RX = re.compile(r"L(\d+)\.safetensors$", re.IGNORECASE)
_MOE_ROLE_RX = re.compile(r"\.(gate_proj|up_proj|down_proj|w1|w2|w3)$")


def _layer_idx_from_shard(shard_path: pathlib.Path, prefixes: list[str]) -> int:
    m = _LAYER_SHARD_RX.search(shard_path.name)
    if m is not None:
        return int(m.group(1))
    for pfx in prefixes:
        m2 = re.search(r"\.layers\.(\d+)\.", pfx) or re.search(r"^layers\.(\d+)\.", pfx)
        if m2 is not None:
            return int(m2.group(1))
    return 0


def _read_srow_energy_per_expert(shard_path: pathlib.Path, pfx: str, hdr: dict[str, Any], data_start: int) -> list[float]:
    """Stream `[E, N]` FP32 `s_row` directly from disk (O(E*N) bytes) and return per-expert RMS^2 energy."""
    info = hdr[f"{pfx}.scales"]
    e_dim, n_dim = int(info["shape"][0]), int(info["shape"][1])
    s0, s1 = int(info["data_offsets"][0]), int(info["data_offsets"][1])
    with shard_path.open("rb") as f:
        f.seek(data_start + s0)
        raw = f.read(s1 - s0)
    vals = struct.unpack(f"<{e_dim * n_dim}f", raw)
    out: list[float] = []
    for e in range(e_dim):
        base = e * n_dim
        acc = 0.0
        for j in range(n_dim):
            v = vals[base + j]
            acc += v * v
        out.append(acc / max(1, n_dim))
    return out


def _resolve_stats_device(device: str) -> str:
    """Resolve `auto`/`cuda`/`cuda:N`/`mps`/`cpu` for `index stats` dequant-diff computation."""
    raw = str(device or "auto").strip().lower()
    if raw == "metal":
        raw = "mps"
    if raw != "auto":
        return "cuda:0" if raw == "cuda" else raw
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda:0"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def _dequant_pair_on_device(
    tw_d: Any,
    sr_d: Any,
    su_ed: Any,
    cb_d: int,
    tw_r: Any,
    sr_r: Any,
    su_er: Any,
    cb_r: int,
    *,
    device: str,
) -> tuple[Any, Any, str]:
    """Dequantize source and ref tensors on `device` with automatic CPU fallback on MPS op failure."""
    from ..decode import dequantize_utq_tensor

    try:
        w_d = dequantize_utq_tensor(tw_d, sr_d, su_ed, cb_id=cb_d, device=device).float()
        w_r = dequantize_utq_tensor(tw_r, sr_r, su_er, cb_id=cb_r, device=device).float()
        return w_d, w_r, device
    except (RuntimeError, NotImplementedError):
        if device.startswith("mps"):
            w_d = dequantize_utq_tensor(tw_d, sr_d, su_ed, cb_id=cb_d, device="cpu").float()
            w_r = dequantize_utq_tensor(tw_r, sr_r, su_er, cb_id=cb_r, device="cpu").float()
            return w_d, w_r, "cpu"
        raise


def _compute_diff_metrics_torch(
    source_shard: pathlib.Path,
    ref_shard: pathlib.Path,
    pfx: str,
    *,
    hessian_tensor: Any | None = None,
    device: str = "cpu",
    device_used_out: list[str] | None = None,
) -> tuple[list[float], list[float], list[float]]:
    """Compute per-expert `(h_err, snr_db, norm2)` by dequantizing source vs higher-bpw ref shard."""
    from safetensors import safe_open

    hdr_d, _, _ = read_safetensors_header(source_shard)
    hdr_r, _, _ = read_safetensors_header(ref_shard)
    meta_d = hdr_d.get("__metadata__", {})
    meta_r = hdr_r.get("__metadata__", {})
    cb_map_d = json.loads(meta_d.get("codebook_map_json", "{}"))
    cb_map_r = json.loads(meta_r.get("codebook_map_json", "{}"))
    su_al_d = json.loads(meta_d.get("signs_alias_json", "{}"))
    su_al_r = json.loads(meta_r.get("signs_alias_json", "{}"))
    raw_cb_d = cb_map_d.get(pfx, meta_d.get("codebook_id"))
    raw_cb_r = cb_map_r.get(pfx, meta_r.get("codebook_id"))
    if raw_cb_d is None or raw_cb_r is None:
        raise ValueError(f"{pfx}: missing codebook_id / codebook_map_json in source or ref shard")
    cb_d = int(raw_cb_d)
    cb_r = int(raw_cb_r)
    su_key_d = f"{pfx}.signs" if f"{pfx}.signs" in hdr_d else su_al_d[pfx]
    su_key_r = f"{pfx}.signs" if f"{pfx}.signs" in hdr_r else su_al_r[pfx]

    with safe_open(str(source_shard), framework="pt", device="cpu") as fd, safe_open(
        str(ref_shard), framework="pt", device="cpu"
    ) as fr:
        tw_d = fd.get_tensor(f"{pfx}.trellis")
        sr_d = fd.get_tensor(f"{pfx}.scales")
        su_d = fd.get_tensor(su_key_d)
        tw_r = fr.get_tensor(f"{pfx}.trellis")
        sr_r = fr.get_tensor(f"{pfx}.scales")
        su_r = fr.get_tensor(su_key_r)

    eff_dev = _resolve_stats_device(device)
    e_dim = int(tw_d.shape[0])
    h_errs: list[float] = []
    snrs: list[float] = []
    norm2s: list[float] = []
    for e in range(e_dim):
        su_ed = su_d[e] if su_d.ndim == 2 else su_d
        su_er = su_r[e] if su_r.ndim == 2 else su_r
        w_d, w_r, eff_dev = _dequant_pair_on_device(
            tw_d[e], sr_d[e], su_ed, cb_d, tw_r[e], sr_r[e], su_er, cb_r, device=eff_dev
        )
        diff = w_d - w_r
        w_sq = float((w_r * w_r).sum().item())
        d_sq = float((diff * diff).sum().item())
        norm2s.append(w_sq / max(1, w_r.numel()))
        if hessian_tensor is not None:
            h_mat = hessian_tensor[e] if hessian_tensor.ndim == 3 else hessian_tensor
            h_f32 = h_mat.to(device=w_r.device, dtype=w_r.dtype)
            num = float(((diff @ h_f32) * diff).sum().item())
            den = float(((w_r @ h_f32) * w_r).sum().item())
            herr = num / max(den, 1e-12)
        else:
            herr = d_sq / max(w_sq, 1e-12)
        h_errs.append(max(0.0, herr))
        snr = 10.0 * math.log10(max(w_sq, 1e-12) / max(d_sq, 1e-12))
        snrs.append(max(-20.0, min(80.0, snr)))
    if device_used_out is not None:
        device_used_out.append(eff_dev)
    return h_errs, snrs, norm2s


def emit_shard_stats(
    out_path: str | pathlib.Path,
    *,
    base_model: str,
    compat_fingerprint: str,
    layers: dict[str, dict[str, Any]],
    rate_x2: int | None = None,
    codebook_id: int | None = None,
    metric_source: str = "encoder_measurement",
    device: str | None = None,
) -> dict[str, Any]:
    """Validate and atomically write a `utq.stats.v1` sidecar (`utq_stats.json`)."""
    doc: dict[str, Any] = {
        "schema_version": UTQ_STATS_SCHEMA,
        "base_model": str(base_model),
        "compat_fingerprint": str(compat_fingerprint),
        "metric_source": str(metric_source),
        "layers": layers,
    }
    if rate_x2 is not None:
        doc["bpw_x2"] = int(rate_x2)
    if codebook_id is not None:
        doc["codebook_id"] = int(codebook_id)
    if device:
        doc["device"] = str(device)
    validate_stats_doc(doc)
    write_json_atomic(pathlib.Path(out_path), doc)
    return doc


def compute_source_stats(
    source_dir: str | pathlib.Path,
    *,
    high_ref_dir: str | pathlib.Path | None = None,
    hessian_dir: str | pathlib.Path | None = None,
    out_path: str | pathlib.Path | None = None,
    base_model: str | None = None,
    device: str = "cpu",
    on_progress: Any | None = None,
) -> dict[str, Any]:
    """Compute and emit `utq_stats.json` (`utq.stats.v1`) for an already-encoded source checkpoint directory.

    When `high_ref_dir` is provided (e.g., a 3.0 bpw sibling source checkpoint), computes exact per-expert
    dequantization-diff `SNR_dB`, `norm2`, and (with optional `hessian_dir`) Hessian-weighted `h_err`.
    When `high_ref_dir` is omitted, streams pure-CPU `.scales` RMS energy per expert with zero torch overhead
    and marks `metric_source='scale_energy_proxy'`.
    """
    ddir = pathlib.Path(source_dir).expanduser().resolve()
    if not ddir.is_dir():
        raise FileNotFoundError(f"Source checkpoint directory does not exist: {ddir}")
    ref_dir = pathlib.Path(high_ref_dir).expanduser().resolve() if high_ref_dir is not None else None
    h_dir = pathlib.Path(hessian_dir).expanduser().resolve() if hessian_dir is not None else None
    if h_dir is not None and ref_dir is None:
        raise ValueError("hessian_dir requires high_ref_dir (cannot compute hessian_weighted_error without a reference)")

    from ._helpers import _list_utq_candidate_shards

    shards = _list_utq_candidate_shards(ddir)
    if not shards:
        raise FileNotFoundError(f"No .safetensors shards found in {ddir}")

    compat_fps: set[str] = set()
    used_devices: set[str] = set()
    layers_out: dict[str, dict[str, Any]] = {}
    uniform_rates: set[int] = set()
    uniform_cbs: set[int] = set()
    metric_source = (
        "scale_energy_proxy"
        if ref_dir is None
        else ("hessian_weighted_error" if h_dir is not None else "weight_error")
    )

    for sp_idx, sp in enumerate(shards, 1):
        verify_utq_safetensors(sp, strict_utq=True, strict_align=False)
        hdr, data_start, _ = read_safetensors_header(sp)
        meta = hdr.get("__metadata__", {})
        cb_map = json.loads(meta.get("codebook_map_json", "{}"))
        rate_map = json.loads(meta.get("bpw_x2_map_json", "{}"))
        moe_pfxs = sorted(
            k[: -len(".trellis")]
            for k, v in hdr.items()
            if k != "__metadata__" and k.endswith(".trellis") and len(v.get("shape", [])) == 4
        )
        if not moe_pfxs:
            continue
        compat_fps.add(shard_compat_fingerprint(sp))

        lidx = _layer_idx_from_shard(sp, moe_pfxs)
        ref_sp = (ref_dir / sp.name) if ref_dir is not None else None
        if ref_sp is not None and not ref_sp.is_file():
            raise FileNotFoundError(f"Reference source shard missing: {ref_sp}")

        h_dict: dict[str, Any] = {}
        if h_dir is not None and ref_sp is not None:
            cand_h = next(
                (
                    p
                    for p in (
                        h_dir / f"layer_{lidx:03d}.pt",
                        h_dir / f"hessian_L{lidx:03d}.pt",
                        h_dir / f"hessian_L{lidx}.pt",
                    )
                    if p.is_file()
                ),
                None,
            )
            if cand_h is None:
                raise FileNotFoundError(
                    f"Missing Hessian file for layer {lidx} under {h_dir} "
                    f"(expected layer_{lidx:03d}.pt or hessian_L{lidx:03d}.pt)"
                )
            import torch

            loaded_h = torch.load(str(cand_h), map_location="cpu", weights_only=True)
            if not isinstance(loaded_h, dict) or not loaded_h:
                raise ValueError(f"Expected non-empty dict in Hessian file {cand_h}")
            h_dict = loaded_h

        proj_entries: dict[str, dict[str, Any]] = {}
        for pfx in moe_pfxs:
            tw_info = hdr[f"{pfx}.trellis"]
            e_dim, n_rt, n_cb, nw = (int(x) for x in tw_info["shape"])
            rx2 = int(rate_map.get(pfx, nw // 4))
            cb_id = int(cb_map.get(pfx, meta.get("codebook_id", 0)))
            uniform_rates.add(rx2)
            uniform_cbs.add(cb_id)
            exp_bytes = n_rt * n_cb * nw * 4

            m_role = _MOE_ROLE_RX.search(pfx)
            role = m_role.group(1) if m_role else pfx
            if ref_sp is not None:
                h_t: Any | None = None
                if h_dir is not None:
                    h_key = "gate_up" if role in ("gate_proj", "up_proj", "w1", "w3") else (
                        "down" if role in ("down_proj", "w2") else role
                    )
                    if pfx in h_dict:
                        h_t = h_dict[pfx]
                    elif role in h_dict:
                        h_t = h_dict[role]
                    elif h_key in h_dict:
                        h_t = h_dict[h_key]
                    else:
                        raise KeyError(
                            f"Layer {lidx} Hessian file lacks key for {pfx!r} (tried {pfx!r}, {role!r}, {h_key!r})"
                        )
                run_devs: list[str] = []
                h_errs, snrs, norm2s = _compute_diff_metrics_torch(
                    sp, ref_sp, pfx, hessian_tensor=h_t, device=device, device_used_out=run_devs
                )
                used_devices.update(run_devs)
            else:
                norm2s = _read_srow_energy_per_expert(sp, pfx, hdr, data_start)
                # Analytic rate-distortion proxy scaled by per-expert row energy
                scale_err = 2.0 ** (-(rx2 * 0.5))
                h_errs = [scale_err * max(1e-6, v) for v in norm2s]
                snrs = [min(60.0, 3.0 * rx2 + 2.0) for _ in range(e_dim)]

            proj_entries[role] = {
                "prefix": pfx,
                "num_experts": e_dim,
                "shape": [e_dim, n_rt * 32, n_cb * 8],
                "bpw_x2": rx2,
                "codebook_id": cb_id,
                "trellis_bytes_per_expert": exp_bytes,
                "h_err_f16_b64": encode_f16_b64(h_errs),
                "snr_db_f16_b64": encode_f16_b64(snrs),
                "norm2_f16_b64": encode_f16_b64(norm2s),
            }

        layers_out[str(lidx)] = {
            "shard": sp.name,
            "shard_bytes": sp.stat().st_size,
            "projections": proj_entries,
        }
        if callable(on_progress):
            on_progress(sp_idx, len(shards), f"L{lidx:03d}")

    if not layers_out:
        raise ValueError(f"No MoE layer shards found in {ddir}")
    if len(compat_fps) != 1:
        raise ValueError(f"Inconsistent compat_fingerprint across shards in {ddir}: {sorted(compat_fps)}")

    eff_base = base_model
    if not eff_base:
        cfg_p = ddir / "utq_config.json"
        if cfg_p.is_file():
            cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            eff_base = cfg.get("base_model") or cfg.get("base_model_id")
    eff_base = str(eff_base or ddir.name)
    dst = pathlib.Path(out_path) if out_path is not None else (ddir / "utq_stats.json")
    if ref_dir is None or not used_devices or "cpu" in used_devices:
        eff_device = "cpu"
    elif len(used_devices) == 1:
        eff_device = next(iter(used_devices))
    else:
        eff_device = _resolve_stats_device(device)
    return emit_shard_stats(
        dst,
        base_model=eff_base,
        compat_fingerprint=next(iter(compat_fps)),
        layers=layers_out,
        rate_x2=next(iter(uniform_rates)) if len(uniform_rates) == 1 else None,
        codebook_id=next(iter(uniform_cbs)) if len(uniform_cbs) == 1 else None,
        metric_source=metric_source,
        device=eff_device,
    )
