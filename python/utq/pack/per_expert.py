# SPDX-License-Identifier: Apache-2.0
"""Hardened, streaming zero-reencode per-expert mixed-bpw MoE shard packer (`utq.v1` + `per_expert_bpw`)."""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import pathlib
import struct
import tempfile
from typing import Any, BinaryIO, Mapping, Sequence

from .._core.compat import (
    check_sources_compatible,
    compute_allocation_digest,
    shard_compat_fingerprint_from_header,
)
from .._core.paths import parse_strict_int, read_safetensors_header
from .constants import (
    UTQ_ALIGN,
    UTQ_BIT_ORDER,
    UTQ_FEATURE_PER_EXPERT,
    UTQ_FEATURE_RATE_1P0, UTQ_FEATURE_RATE_HIGH,
    UTQ_MIN_READER_VERSION,
    UTQ_MUL_CONST,
    UTQ_SCALE_FACTOR,
    UTQ_STREAM_CHUNK,
    valid_bpw_codebook,
)
from .verify_shard import verify_utq_safetensors

_PRESERVED_PROVENANCE_KEYS: tuple[str, ...] = (
    "model_dir_name",
    "model_fingerprint",
    "weight_content_fp",
    "layer_idx",
    "scope",
    "adapter",
    "encoder_tag",
    "seed",
    "block_ldl",
    "damp",
    "shrink_alpha",
    "warm_steps",
    "used_hessian",
    "used_hessian_all",
    "hessian_mode",
    "hessian_fingerprint",
    "cal_docs",
    "cal_len",
    "cal_file",
    "cal_file_sha256",
    "cal_shuffle_seed",
)


def _read_exact(fh: BinaryIO, offset: int, nbytes: int, ctx: str) -> bytes:
    fh.seek(offset)
    data = fh.read(nbytes)
    if len(data) != nbytes:
        raise ValueError(f"{ctx}: short read ({len(data)} != {nbytes} bytes at offset {offset})")
    return data


def _stream_exact(src: BinaryIO, dst: BinaryIO, offset: int, nbytes: int, ctx: str) -> None:
    src.seek(offset)
    rem = nbytes
    while rem > 0:
        chunk = src.read(min(rem, UTQ_STREAM_CHUNK))
        if not chunk:
            raise ValueError(f"{ctx}: short stream read ({nbytes - rem} != {nbytes} bytes)")
        dst.write(chunk)
        rem -= len(chunk)


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(UTQ_STREAM_CHUNK)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _detect_single_layer_triplet(hdr: Mapping[str, Any]) -> tuple[str, str, str]:
    trellis_keys = sorted(k.removesuffix(".trellis") for k in hdr if k != "__metadata__" and k.endswith(".trellis"))
    key_set = set(trellis_keys)
    found: list[tuple[str, str, str]] = []
    for pfx in trellis_keys:
        if pfx.endswith(".gate_proj"):
            root = pfx[: -len(".gate_proj")]
            u, d = f"{root}.up_proj", f"{root}.down_proj"
            if u in key_set and d in key_set:
                found.append((pfx, u, d))
        elif pfx.endswith(".w1"):
            root = pfx[: -len(".w1")]
            u, d = f"{root}.w3", f"{root}.w2"
            if u in key_set and d in key_set:
                found.append((pfx, u, d))
    if len(found) != 1:
        raise ValueError(f"Expected exactly 1 MoE (gate/up/down or w1/w3/w2) triplet per shard, found {len(found)}")
    triplet_set = set(found[0])
    extra_trellis = sorted(key_set - triplet_set)
    if extra_trellis:
        raise ValueError(f"Refusing to drop non-MoE quantized tensors in shard: {extra_trellis[:4]}")
    return found[0]


def _resolve_su_key(hdr: Mapping[str, Any], meta: Mapping[str, Any], pfx: str) -> str:
    direct = f"{pfx}.signs"
    alias_raw = meta.get("signs_alias_json")
    alias_target: str | None = None
    if alias_raw:
        amap = json.loads(str(alias_raw))
        if isinstance(amap, dict) and pfx in amap:
            alias_target = str(amap[pfx])
    if direct in hdr and alias_target is not None and alias_target != direct:
        raise ValueError(f"{pfx}: conflicting direct .signs and signs_alias_json={alias_target!r}")
    if direct in hdr:
        return direct
    if alias_target and alias_target in hdr:
        return alias_target
    raise ValueError(f"Missing signs tensor for {pfx}")


def _resolve_explicit_cb_id(meta: Mapping[str, Any], pfx: str, rate_x2: int, src_label: str) -> int:
    """Strictly resolve codebook_id from shard metadata; NEVER guess when absent."""
    cb_id: int | None = None
    if "codebook_map_json" in meta:
        cmap = json.loads(str(meta["codebook_map_json"]))
        if not isinstance(cmap, dict) or pfx not in cmap:
            raise ValueError(f"{src_label}: codebook_map_json missing explicit entry for {pfx!r}")
        cb_id = parse_strict_int(cmap[pfx])
    if "codebook_id" in meta:
        scalar_cb = parse_strict_int(meta["codebook_id"])
        if cb_id is not None and cb_id != scalar_cb:
            raise ValueError(f"{src_label}: codebook_id={scalar_cb} conflicts with codebook_map_json={cb_id}")
        if cb_id is None:
            cb_id = scalar_cb
    if cb_id is None:
        raise ValueError(f"{src_label}: missing explicit codebook_id / codebook_map_json for {pfx!r}")
    if not valid_bpw_codebook(rate_x2, cb_id):
        raise ValueError(f"{src_label}: invalid (bpw_x2={rate_x2}, codebook_id={cb_id}) for {pfx!r}")
    return cb_id


def pack_per_expert_moe_shard(
    source_shards: Mapping[int, str | pathlib.Path],
    expert_rates: Sequence[int] | Mapping[str, Sequence[int]],
    out_path: str | pathlib.Path,
    *,
    require_weight_fp: bool = True,
    force_flat: bool = False,
) -> dict[str, Any]:
    """Combine a verified, 16 KiB-aligned per-expert mixed-bpw MoE shard with zero re-encoding.

    - Strictly runs `verify_utq_safetensors(..., strict_utq=True)` on every input source shard.
    - Enforces cross-source provenance (`model_fingerprint`, `weight_content_fp`, `seed`, `layer_idx`)
      AND byte-identical `s_u` across source checkpoints.
    - Emits single-bpw projections as standard rectangular `utq.v1` `.trellis` unless `force_flat=True`.
    - Places all `U8` tables (`.expert_bpw_x2`, `.expert_codebook_id`) AFTER multibyte tensors so every
      `U32`/`F32` tensor is 4 B / 16 KiB aligned.
    - Streams payloads directly from source files into a unique temp file, `fsync`s, verifies with
      `verify_utq_safetensors(..., strict_utq=True, strict_align=True)`, then atomically replaces `out_path`.
    """
    if not source_shards:
        raise ValueError("source_shards must be non-empty")

    src_paths: dict[int, pathlib.Path] = {}
    parsed: dict[int, tuple[dict[str, Any], int, dict[str, Any]]] = {}
    source_metas: list[tuple[str, dict[str, Any]]] = []
    source_shas: dict[str, str] = {}

    for r_raw, p_raw in sorted(source_shards.items()):
        r = parse_strict_int(r_raw)
        if not (2 <= r <= 16):
            raise ValueError(f"Invalid source bpw_x2={r} (expected 2..16)")
        p = pathlib.Path(p_raw)
        verify_utq_safetensors(p, strict_utq=True)
        hdr, data_start, _ = read_safetensors_header(p)
        meta = dict(hdr.get("__metadata__", {}))
        src_paths[r] = p
        parsed[r] = (hdr, data_start, meta)
        source_metas.append((f"bpw_x2={r}:{p.name}", meta))
        source_shas[str(r)] = _sha256_file(p)

    compat_info = check_sources_compatible(source_metas, require_weight_fp=require_weight_fp, require_same_layer=True)

    ref_rate = sorted(parsed)[0]
    ref_hdr, ref_base, ref_meta = parsed[ref_rate]
    g_pfx, u_pfx, d_pfx = _detect_single_layer_triplet(ref_hdr)
    role_map = [("gate", g_pfx), ("up", u_pfx), ("down", d_pfx)]

    orig_shapes_out: dict[str, list[int]] = {}
    if "orig_shapes_json" in ref_meta:
        orig_shapes_out = json.loads(str(ref_meta["orig_shapes_json"]))

    # Plan streaming entries: multibyte first, U8 tables strictly last.
    # Each plan entry: (tensor_name, dtype, shape, nbytes, payload_source)
    # where payload_source is either `bytes` or `list[tuple[int, int, int]]` = [(rate_key, file_off, length), ...]
    multibyte_entries: list[tuple[str, str, list[int], int, bytes | list[tuple[int, int, int]]]] = []
    u8_entries: list[tuple[str, str, list[int], int, bytes]] = []

    su_alias_out: dict[str, str] = {}
    emitted_su: dict[str, bytes] = {}
    emitted_su_key: dict[str, str] = {}
    rect_rates: dict[str, int] = {}
    rect_cbs: dict[str, int] = {}
    alloc_rates: dict[str, list[int]] = {}
    alloc_cbs: dict[str, list[int]] = {}
    kind_map_out: dict[str, str] = {}
    rate_hist: dict[int, int] = {}
    total_trellis_bytes = 0
    total_experts_ref: int | None = None
    any_flat = False

    with contextlib.ExitStack() as stack:
        open_files: dict[int, BinaryIO] = {
            r: stack.enter_context(src_paths[r].open("rb")) for r in sorted(src_paths)
        }

        for role, pfx in role_map:
            ref_tw = ref_hdr[f"{pfx}.trellis"]
            e_dim, n_rt, n_cb, _ = [int(x) for x in ref_tw["shape"]]
            if total_experts_ref is None:
                total_experts_ref = e_dim
            elif total_experts_ref != e_dim:
                raise ValueError(f"Inconsistent expert count E={e_dim} vs {total_experts_ref}")

            if isinstance(expert_rates, Mapping):
                if role in expert_rates:
                    raw_rates = expert_rates[role]
                elif pfx in expert_rates:
                    raw_rates = expert_rates[pfx]
                else:
                    raise ValueError(f"expert_rates mapping missing key {role!r} or {pfx!r}")
            else:
                raw_rates = expert_rates
            rates_e = [parse_strict_int(x) for x in raw_rates]
            if len(rates_e) != e_dim:
                raise ValueError(f"expert_rates[{role}] length {len(rates_e)} != E={e_dim}")
            for r_e in rates_e:
                if r_e not in parsed:
                    raise ValueError(f"bpw_x2={r_e} missing from source_shards ({sorted(parsed)})")

            used_rates = sorted(set(rates_e))
            ref_su_key = _resolve_su_key(ref_hdr, ref_meta, pfx)
            ref_su_info = ref_hdr[ref_su_key]
            ref_su_off = ref_base + int(ref_su_info["data_offsets"][0])
            ref_su_len = int(ref_su_info["data_offsets"][1]) - int(ref_su_info["data_offsets"][0])
            ref_su_bytes = _read_exact(open_files[ref_rate], ref_su_off, ref_su_len, f"{pfx}.signs")
            ref_su_shape = [int(x) for x in ref_su_info["shape"]]

            ref_sr_info = ref_hdr[f"{pfx}.scales"]
            n_dim = int(ref_sr_info["shape"][1])
            if n_dim != n_rt * 32:
                raise ValueError(f"{pfx}.scales shape[1]={n_dim} != 32*n_rt={n_rt * 32}")

            cb_by_rate: dict[int, int] = {}
            tw_base_by_rate: dict[int, tuple[int, int]] = {}
            sr_base_by_rate: dict[int, tuple[int, int]] = {}
            for r in used_rates:
                hdr_r, base_r, meta_r = parsed[r]
                if f"{pfx}.trellis" not in hdr_r or f"{pfx}.scales" not in hdr_r:
                    raise ValueError(f"{src_paths[r].name}: missing {pfx}.trellis or .scales")
                tw_r = hdr_r[f"{pfx}.trellis"]
                if tw_r["dtype"] != "U32" or tw_r["shape"] != [e_dim, n_rt, n_cb, 4 * r]:
                    raise ValueError(f"{src_paths[r].name}: {pfx}.trellis shape/dtype mismatch {tw_r}")
                sr_r = hdr_r[f"{pfx}.scales"]
                if sr_r["dtype"] != "F32" or sr_r["shape"] != [e_dim, n_dim]:
                    raise ValueError(f"{src_paths[r].name}: {pfx}.scales shape/dtype mismatch {sr_r}")
                su_key_r = _resolve_su_key(hdr_r, meta_r, pfx)
                su_info_r = hdr_r[su_key_r]
                if su_info_r["shape"] != ref_su_shape:
                    raise ValueError(f"{src_paths[r].name}: {pfx}.signs shape mismatch")
                su_bytes_r = _read_exact(
                    open_files[r],
                    base_r + int(su_info_r["data_offsets"][0]),
                    int(su_info_r["data_offsets"][1]) - int(su_info_r["data_offsets"][0]),
                    f"{src_paths[r].name}:{pfx}.signs",
                )
                if su_bytes_r != ref_su_bytes:
                    raise ValueError(f"{pfx}: signs byte mismatch between bpw_x2={ref_rate} and bpw_x2={r}")
                if "orig_shapes_json" in meta_r:
                    os_r = json.loads(str(meta_r["orig_shapes_json"])).get(pfx)
                    if os_r != orig_shapes_out.get(pfx):
                        raise ValueError(f"{pfx}: orig_shape mismatch across sources ({os_r} vs {orig_shapes_out.get(pfx)})")

                cb_by_rate[r] = _resolve_explicit_cb_id(meta_r, pfx, r, src_paths[r].name)
                tw_base_by_rate[r] = (base_r + int(tw_r["data_offsets"][0]), n_rt * n_cb * (4 * r) * 4)
                sr_base_by_rate[r] = (base_r + int(sr_r["data_offsets"][0]), n_dim * 4)

            cbs_e = [cb_by_rate[r_e] for r_e in rates_e]
            alloc_rates[pfx] = rates_e
            alloc_cbs[pfx] = cbs_e
            kind_map_out[pfx] = "moe"
            for r_e in rates_e:
                rate_hist[r_e] = rate_hist.get(r_e, 0) + 1

            is_uniform_proj = (len(used_rates) == 1) and (not force_flat)
            tw_slices: list[tuple[int, int, int]] = []
            sr_slices: list[tuple[int, int, int]] = []
            proj_tw_bytes = 0
            for e_idx, r_e in enumerate(rates_e):
                tw_off0, exp_tw_b = tw_base_by_rate[r_e]
                sr_off0, exp_sr_b = sr_base_by_rate[r_e]
                tw_slices.append((r_e, tw_off0 + e_idx * exp_tw_b, exp_tw_b))
                sr_slices.append((r_e, sr_off0 + e_idx * exp_sr_b, exp_sr_b))
                proj_tw_bytes += exp_tw_b
            total_trellis_bytes += proj_tw_bytes

            if is_uniform_proj:
                r0 = used_rates[0]
                rect_rates[pfx] = r0
                rect_cbs[pfx] = cb_by_rate[r0]
                multibyte_entries.append((f"{pfx}.trellis", "U32", [e_dim, n_rt, n_cb, 4 * r0], proj_tw_bytes, tw_slices))
            else:
                any_flat = True
                multibyte_entries.append((f"{pfx}.trellis_flat", "U32", [proj_tw_bytes // 4], proj_tw_bytes, tw_slices))
                u8_entries.append((f"{pfx}.expert_bpw_x2", "U8", [e_dim], e_dim, bytes(rates_e)))
                u8_entries.append((f"{pfx}.expert_codebook_id", "U8", [e_dim], e_dim, bytes(cbs_e)))

            multibyte_entries.append((f"{pfx}.scales", "F32", [e_dim, n_dim], e_dim * n_dim * 4, sr_slices))

            if role == "up" and "gate" in emitted_su and emitted_su["gate"] == ref_su_bytes:
                su_alias_out[pfx] = emitted_su_key["gate"]
            else:
                su_tname = f"{pfx}.signs"
                multibyte_entries.append((su_tname, "U32", ref_su_shape, len(ref_su_bytes), ref_su_bytes))
                emitted_su[role] = ref_su_bytes
                emitted_su_key[role] = su_tname

        all_entries: list[tuple[str, str, list[int], int, bytes | list[tuple[int, int, int]]]] = (
            multibyte_entries + u8_entries
        )

        req_feats = ["lsb_ring", "packed_1bit_u32_signs"]
        if any_flat:
            req_feats.append(UTQ_FEATURE_PER_EXPERT)
        if 2 in rate_hist:
            req_feats.append(UTQ_FEATURE_RATE_1P0)
        if any(r >= 13 for r in rate_hist):
            req_feats.append(UTQ_FEATURE_RATE_HIGH)
        min_ver = UTQ_MIN_READER_VERSION

        meta_out: dict[str, str] = {
            "schema_version": "utq.v1",
            "format": "utq.v1",
            "format_version": "1",
            "min_reader_version": str(min_ver),
            "required_features_json": json.dumps(req_feats, separators=(",", ":")),
            "bit_order": UTQ_BIT_ORDER,
            "mul_const": f"0x{UTQ_MUL_CONST:08X}",
            "tile_shape": "32x8",
            "tail_bite": "true",
            "hadamard_block": "128",
            "rot_out": "false",
            "signs_dtype": "packed_1bit_u32",
            "scale_factor": str(UTQ_SCALE_FACTOR),
            "kind_map_json": json.dumps(kind_map_out, sort_keys=True, separators=(",", ":")),
            "source_shards_sha256_json": json.dumps(source_shas, sort_keys=True, separators=(",", ":")),
            "allocation_digest": compute_allocation_digest(alloc_rates, alloc_cbs),
        }
        for pk in _PRESERVED_PROVENANCE_KEYS:
            if pk in ref_meta and str(ref_meta[pk]).strip():
                meta_out[pk] = str(ref_meta[pk])
        if "layer_provenance_fingerprint" in compat_info:
            meta_out["layer_provenance_fingerprint"] = compat_info["layer_provenance_fingerprint"]
        if su_alias_out:
            meta_out["signs_alias_json"] = json.dumps(su_alias_out, sort_keys=True, separators=(",", ":"))
        if orig_shapes_out:
            meta_out["orig_shapes_json"] = json.dumps(orig_shapes_out, sort_keys=True, separators=(",", ":"))
        if rect_rates:
            meta_out["bpw_x2_map_json"] = json.dumps(rect_rates, sort_keys=True, separators=(",", ":"))
            if not any_flat and len(set(rect_rates.values())) == 1:
                meta_out["bpw_x2"] = str(next(iter(rect_rates.values())))
        if rect_cbs:
            meta_out["codebook_map_json"] = json.dumps(rect_cbs, sort_keys=True, separators=(",", ":"))
            if not any_flat and len(set(rect_cbs.values())) == 1:
                meta_out["codebook_id"] = str(next(iter(rect_cbs.values())))

        header: dict[str, Any] = {"__metadata__": meta_out}
        offset = 0
        for name, dtype, shape, nbytes, _ in all_entries:
            header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + nbytes]}
            offset += nbytes
        try:
            meta_out["compat_fingerprint"] = shard_compat_fingerprint_from_header(header, ctx=str(out_path))
        except ValueError:
            pass

        hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        pad = (UTQ_ALIGN - ((8 + len(hdr_bytes)) % UTQ_ALIGN)) % UTQ_ALIGN
        hdr_bytes += b" " * pad

        out_p = pathlib.Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{out_p.name}.", suffix=".tmp", dir=str(out_p.parent))
        tmp_p = pathlib.Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as dst:
                dst.write(struct.pack("<Q", len(hdr_bytes)))
                dst.write(hdr_bytes)
                for name, _, _, _, src_spec in all_entries:
                    if isinstance(src_spec, bytes):
                        dst.write(src_spec)
                    else:
                        for r_k, off_k, len_k in src_spec:
                            _stream_exact(open_files[r_k], dst, off_k, len_k, f"{name}[r={r_k}]")
                dst.flush()
                os.fsync(dst.fileno())
            verify_utq_safetensors(tmp_p, strict_utq=True, strict_align=True)
            os.replace(tmp_p, out_p)
        except Exception:
            if tmp_p.exists():
                tmp_p.unlink()
            raise

    total_slots = max(1, sum(rate_hist.values()))
    avg_bpw = sum(r * 0.5 * cnt for r, cnt in rate_hist.items()) / total_slots
    return {
        "out_path": str(out_p),
        "bytes": out_p.stat().st_size,
        "trellis_bytes": total_trellis_bytes,
        "experts": total_experts_ref,
        "min_reader_version": min_ver,
        "avg_bpw": round(avg_bpw, 4),
        "allocation_digest": meta_out["allocation_digest"],
        "compat_fingerprint": meta_out.get("compat_fingerprint", ""),
        "layer_provenance_fingerprint": meta_out.get("layer_provenance_fingerprint", ""),
        "rate_hist_projections": {str(k): v for k, v in sorted(rate_hist.items())},
    }
