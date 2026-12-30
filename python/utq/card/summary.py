# SPDX-License-Identifier: Apache-2.0
"""Verified `utq.v1` directory summarizer and formatting helpers for `utq.card` (stdlib-only)."""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
from typing import Any

from .._checkpoint import two_matrix
from .._core.compat import compute_dir_compat_fingerprint
from .._core.geometry import GIB
from .._core.paths import assert_contained_file, read_safetensors_header, validate_safe_rel_path
from ..pack import CB_SPECS, verify_utq_dir
from ..pack.ple_fp8 import is_ple_ngram_tensor_key
from ..vision.detect import detect_vision_quantization, is_vision_tensor_key
from .license import _detect_license_spdx, _find_license_files

DEFAULT_SPEC_REPO_URL = "https://github.com/swbiggart/utq"
DEFAULT_X_HANDLE: str | None = None
DEFAULT_OTHER_LICENSE_NAME = "upstream-license"
_AUX_EXCLUDED_NAMES = frozenset({"README.md", "readme.md"})


def _card_text(value: Any) -> str:
    from ..cli.plan_replay import contains_private_text

    if not isinstance(value, str) or not value.isprintable() or any(c in value for c in "`<>[]|"):
        return ""
    return "" if contains_private_text(value) else value.strip()


def _card_list(values: Any) -> list[str]:
    return [text for v in values if (text := _card_text(v))] if isinstance(values, (tuple, list)) else []


def _card_encoder_metadata(raw: Any) -> dict[str, Any]:
    allowed = ("scope", "block_ldl", "damp", "shrink_alpha", "warm_steps", "used_hessian",
               "cal_docs", "cal_len", "cal_shuffle_seed", "encoder_tag")
    result = {}
    if isinstance(raw, dict):
        for key in allowed:
            value = raw.get(key)
            if isinstance(value, (bool, int)) or (isinstance(value, float) and math.isfinite(value)):
                result[key] = value
            elif text := _card_text(value):
                result[key] = text
    return result


def _fmt_gib(nbytes: int) -> str:
    return f"{nbytes / GIB:.3f} GiB"


def _fmt_bytes(nbytes: int) -> str:
    return f"{nbytes:,} B"


def _fmt_bpw(rate_x2: int) -> str:
    val = rate_x2 / 2.0
    return f"{val:.1f}"


def _read_optional_json(mdir: pathlib.Path, rel_name: str) -> dict[str, Any]:
    path = assert_contained_file(mdir, rel_name, "summarize_utq_dir")
    if path is None:
        return {}
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def summarize_utq_dir(
    model_dir: str | pathlib.Path,
    *,
    strict_align: bool = False,
    check_sha256: bool = False,
    allow_empty_passthrough: bool = False,
) -> dict[str, Any]:
    """Verify a `utq.v1` directory and compute exact all-in bytes, rate/codebook stats, and provenance."""
    mdir = pathlib.Path(model_dir)
    ver = verify_utq_dir(
        mdir,
        strict_utq=True,
        strict_align=strict_align,
        verify_hashes=check_sha256,
        allow_empty_passthrough=allow_empty_passthrough,
    )
    ucfg = _read_optional_json(mdir, "utq_config.json")
    mcfg = _read_optional_json(mdir, "config.json")
    cfg_p = assert_contained_file(mdir, "utq_config.json", "summarize_utq_dir")
    utq_config_sha256 = hashlib.sha256(cfg_p.read_bytes()).hexdigest() if cfg_p is not None else None

    passthrough_names = set(str(s) for s in (ucfg.get("passthrough_shards") or []))
    utq_shard_names: set[str] = set()
    utq_shard_bytes = 0
    passthrough_shard_bytes = 0
    ple_bytes = 0
    passthrough_params = 0
    aligned_shards = 0
    shard_rows: list[dict[str, Any]] = []
    utq_shard_headers: list[tuple[str, dict[str, Any]]] = []

    for sinfo in ver.get("shards") or []:
        sp = pathlib.Path(sinfo["path"])
        sname = sp.name
        fsize = int(sp.stat().st_size)
        is_aligned = bool(sinfo.get("aligned_16kb", False))
        if is_aligned:
            aligned_shards += 1
        is_pt = sname in passthrough_names or int(sinfo.get("n_trellis", 0)) == 0
        if is_pt:
            passthrough_names.add(sname)
            passthrough_shard_bytes += fsize
            role = "passthrough"
            try:
                pt_hdr, _, _ = read_safetensors_header(sp)
                for k, v in pt_hdr.items():
                    if k != "__metadata__" and isinstance(v, dict) and isinstance(v.get("shape"), list):
                        passthrough_params += math.prod(int(d) for d in v["shape"]) if v["shape"] else 1
                        if is_ple_ngram_tensor_key(k):
                            offs = v.get("data_offsets")
                            if isinstance(offs, list) and len(offs) == 2:
                                ple_bytes += max(0, int(offs[1]) - int(offs[0]))
            except Exception:
                pass
        else:
            utq_shard_names.add(sname)
            utq_shard_bytes += fsize
            role = "utq"
            sh_hdr, _, _ = read_safetensors_header(sp)
            utq_shard_headers.append((sname, sh_hdr))
        shard_rows.append({
            "name": sname,
            "role": role,
            "bytes": fsize,
            "n_tensors": int(sinfo.get("n_tensors", 0)),
            "n_trellis": int(sinfo.get("n_trellis", 0)),
            "aligned_16kb": is_aligned,
        })

    compat_fp = compute_dir_compat_fingerprint(utq_shard_headers, ctx=str(mdir))
    raw_cfg_cfp = ucfg.get("compat_fingerprint")
    if raw_cfg_cfp is not None and str(raw_cfg_cfp).strip():
        norm_cfg_cfp = str(raw_cfg_cfp).strip().lower()
        if len(norm_cfg_cfp) != 64 or any(c not in "0123456789abcdef" for c in norm_cfg_cfp):
            raise ValueError(f"{mdir}/utq_config.json: invalid compat_fingerprint={raw_cfg_cfp!r}")
        if compat_fp is not None and norm_cfg_cfp != compat_fp:
            raise ValueError(
                f"{mdir}/utq_config.json: compat_fingerprint={norm_cfg_cfp!r} disagrees with "
                f"canonical shard digest {compat_fp!r}"
            )

    weight_bytes = utq_shard_bytes + passthrough_shard_bytes
    tracked_shard_names = utq_shard_names | passthrough_names

    aux_files_bytes = 0
    for entry in sorted(mdir.iterdir()):
        if entry.name.startswith(".") or entry.name in _AUX_EXCLUDED_NAMES:
            continue
        if entry.name in tracked_shard_names or entry.suffix == ".safetensors":
            continue
        v_errs: list[str] = []
        safe_entry = validate_safe_rel_path(mdir, entry.name, "summarize_utq_dir", v_errs)
        if v_errs or safe_entry is None or not safe_entry.is_file():
            continue
        aux_files_bytes += int(safe_entry.stat().st_size)

    all_files_bytes = weight_bytes + aux_files_bytes

    tensors_cfg = ucfg.get("tensors") if isinstance(ucfg.get("tensors"), dict) else {}
    kind_counts: dict[str, int] = {}
    rate_counts: dict[int, int] = {}
    cb_counts: dict[int, int] = {}
    total_quant_elems = 0
    weighted_rate_x2 = 0

    vision = detect_vision_quantization(ucfg)
    for prefix, tinfo in tensors_cfg.items():
        if is_vision_tensor_key(prefix):
            continue
        if not isinstance(tinfo, dict):
            continue
        kind = str(tinfo.get("kind", "dense"))
        kind_counts[kind] = kind_counts.get(kind, 0) + 1
        shape = tinfo.get("orig_shape") or tinfo.get("shape") or []
        elems = math.prod(int(d) for d in shape) if shape else 0
        total_quant_elems += elems
        if tinfo.get("per_expert") is True or "bpw_x2_set" in tinfo:
            rset = [int(r) for r in (tinfo.get("bpw_x2_set") or [])]
            cset = [int(c) for c in (tinfo.get("codebook_id_set") or [])]
            for r in rset:
                rate_counts[r] = rate_counts.get(r, 0) + 1
            for c in cset:
                cb_counts[c] = cb_counts.get(c, 0) + 1
            avg_rx2 = float(tinfo.get("avg_bpw", 0.0)) * 2.0 if tinfo.get("avg_bpw") else (
                (sum(rset) / len(rset)) if rset else 0.0
            )
            weighted_rate_x2 += int(round(elems * avg_rx2))
        else:
            rx2 = int(tinfo["bpw_x2"])
            cid = int(tinfo["codebook_id"])
            rate_counts[rx2] = rate_counts.get(rx2, 0) + 1
            cb_counts[cid] = cb_counts.get(cid, 0) + 1
            weighted_rate_x2 += elems * rx2

    if total_quant_elems > 0:
        avg_quant_bpw = (weighted_rate_x2 / total_quant_elems) / 2.0
    elif rate_counts:
        avg_quant_bpw = (sum(r * c for r, c in rate_counts.items()) / sum(rate_counts.values())) / 2.0
    else:
        avg_quant_bpw = 0.0

    min_rate_x2 = min(rate_counts) if rate_counts else 0
    max_rate_x2 = max(rate_counts) if rate_counts else 0

    encoder_meta = _card_encoder_metadata(ucfg.get("encoder_metadata"))
    notices = [pathlib.Path(n).name for n in _card_list(ucfg.get("copied_notices"))]
    if not notices:
        for cand in sorted(mdir.iterdir()):
            u = cand.name.upper()
            if not (u.startswith("LICENSE") or u.startswith("NOTICE") or u == "MODEL_LICENSE"):
                continue
            v_errs = []
            safe_cand = validate_safe_rel_path(mdir, cand.name, "summarize_utq_dir", v_errs)
            if not v_errs and safe_cand is not None and safe_cand.is_file() and _card_text(cand.name):
                notices.append(cand.name)

    text_cfg = mcfg.get("text_config") if isinstance(mcfg.get("text_config"), dict) else {}
    architectures = _card_list(mcfg.get("architectures"))
    model_type = _card_text(mcfg.get("model_type") or text_cfg.get("model_type"))
    num_hidden_layers = mcfg.get("num_hidden_layers", text_cfg.get("num_hidden_layers"))

    codebook_summary = [
        {
            "id": cid,
            "name": CB_SPECS[cid][0] if cid in CB_SPECS else f"cb{cid}",
            "n_tensors": cb_counts[cid],
        }
        for cid in sorted(cb_counts)
    ]
    rate_summary = [
        {
            "bpw_x2": rx2,
            "bpw": rx2 / 2.0,
            "n_tensors": rate_counts[rx2],
        }
        for rx2 in sorted(rate_counts)
    ]

    lic_files = _card_list([p.name for p in _find_license_files(mdir)])
    primary_lic_file = "LICENSE" if "LICENSE" in lic_files else (lic_files[0] if lic_files else None)

    total_represented_params = total_quant_elems + vision["vision_params"] + passthrough_params
    effective_weight_bpw = (
        (weight_bytes * 8.0) / float(total_represented_params) if total_represented_params > 0 else 0.0
    )
    plan_cfg = ucfg.get("plan") if isinstance(ucfg.get("plan"), dict) else {}
    plan_summary = plan_cfg.get("summary") if isinstance(plan_cfg.get("summary"), dict) else {}
    plan_est_res = plan_summary.get("estimated_resident_gib")
    estimated_resident_gib = (
        round(float(plan_est_res), 6)
        if isinstance(plan_est_res, (int, float)) and math.isfinite(float(plan_est_res)) and float(plan_est_res) > 0
        else round(weight_bytes / GIB, 6)
    )

    keys = set(ucfg.get("tensors") or {}) | set(ucfg.get("passthrough_tensors") or {})
    keys.update(_read_optional_json(mdir, "model.safetensors.index.json").get("weight_map") or {})
    return {
        "is_2matrix_moe": two_matrix(" ".join([model_type, *architectures]).lower(), {**mcfg, **text_cfg}, keys),
        "has_conversion_recipe": _read_optional_json(mdir, "utq_recipe.json").get("schema") == "utq.convert_recipe.v1",
        "schema_version": str(ucfg.get("schema_version") or ucfg.get("format") or "utq.v1"),
        "min_reader_version": int(ver["min_reader_version"]),
        "packaging_mode": str(ver["packaging_mode"]),
        "required_features": _card_list(ucfg.get("required_features")),
        "compat_fingerprint": compat_fp,
        "utq_config_sha256": utq_config_sha256,
        "n_shards": int(ver["n_shards"]),
        "n_utq_shards": int(ver["n_utq_shards"]),
        "n_passthrough_shards": int(ver["n_passthrough_shards"]),
        "aligned_shards": aligned_shards,
        "n_quantized_tensors": int(ver["n_tensors"]),
        "n_text_quantized_tensors": len(tensors_cfg) - vision["vision_tensor_count"],
        "n_vision_quantized_tensors": vision["vision_tensor_count"],
        "vision_quantization": vision,
        "n_passthrough_tensors": int(ver["n_passthrough_tensors"]),
        "kind_counts": dict(sorted(kind_counts.items())),
        "utq_shard_bytes": utq_shard_bytes,
        "passthrough_shard_bytes": passthrough_shard_bytes,
        "ple_bytes": ple_bytes,
        "ple_gib": round(ple_bytes / GIB, 6),
        "non_ple_weight_bytes": max(0, weight_bytes - ple_bytes),
        "non_ple_weight_gib": round(max(0, weight_bytes - ple_bytes) / GIB, 6),
        "total_bytes": weight_bytes,
        "total_gib": round(weight_bytes / GIB, 6),
        "weights_gib": round(weight_bytes / GIB, 6),
        "utq_shard_gib": round(utq_shard_bytes / GIB, 6),
        "passthrough_shard_gib": round(passthrough_shard_bytes / GIB, 6),
        "aux_files_bytes": aux_files_bytes,
        "all_files_bytes": all_files_bytes,
        "all_files_gib": round(all_files_bytes / GIB, 6),
        "checkpoint_gib": round(all_files_bytes / GIB, 6),
        "estimated_resident_gib": estimated_resident_gib,
        "min_rate_x2": min_rate_x2,
        "max_rate_x2": max_rate_x2,
        "avg_quant_bpw": round(avg_quant_bpw, 4),
        "effective_weight_bpw": round(effective_weight_bpw, 4),
        "rates": rate_summary,
        "codebooks": codebook_summary,
        "base_revision": _card_text(ucfg.get("base_revision")) or None,
        "base_manifest_sha256": str(ucfg["base_manifest_sha256"]) if ucfg.get("base_manifest_sha256") else None,
        "copied_notices": notices,
        "license_files": lic_files,
        "primary_license_file": primary_lic_file,
        "encoder_metadata": encoder_meta,
        "model_type": model_type or None,
        "architectures": architectures,
        "num_hidden_layers": int(num_hidden_layers) if isinstance(num_hidden_layers, int) else None,
        "detected_license": _detect_license_spdx(mdir),
        "warnings": list(ver.get("warnings") or []),
        "shards": shard_rows,
    }


__all__ = [
    "DEFAULT_OTHER_LICENSE_NAME",
    "DEFAULT_SPEC_REPO_URL",
    "DEFAULT_X_HANDLE",
    "_AUX_EXCLUDED_NAMES",
    "_fmt_bpw",
    "_fmt_bytes",
    "_fmt_gib",
    "_read_optional_json",
    "summarize_utq_dir",
]
