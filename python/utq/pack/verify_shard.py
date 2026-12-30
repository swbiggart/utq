# SPDX-License-Identifier: Apache-2.0
"""Single-shard `utq.v1` safetensors verifier and ABI/feature/shape validators."""
from __future__ import annotations

import json
import math
import pathlib
from typing import Any

from .._core.paths import parse_strict_int, read_safetensors_header
from .constants import (
    CB_SPECS,
    DTYPE_ITEMSIZE,
    UTQ_ALIGN,
    UTQ_BIT_ORDER,
    UTQ_KNOWN_FEATURES,
    UTQ_FEATURE_RATE_HIGH,
    UTQ_MAX_READER_VERSION,
    UTQ_MUL_CONST,
    UTQ_SCALE_FACTOR,
    UTQ_VALID_KINDS,
    valid_bpw_codebook,
)
from .verify_per_expert import verify_per_expert_tensors


def _parse_min_reader_version(
    raw: Any, ctx: str, errors: list[str], *, required: bool = False
) -> int | None:
    """Validate `min_reader_version` gate (integer in `1..UTQ_MAX_READER_VERSION`)."""
    if raw is None:
        if required:
            errors.append(f"{ctx}: missing required min_reader_version")
        return None
    if isinstance(raw, bool):
        errors.append(f"{ctx}: invalid boolean min_reader_version={raw!r}")
        return None
    try:
        iv = parse_strict_int(raw)
    except (TypeError, ValueError):
        errors.append(f"{ctx}: invalid min_reader_version={raw!r}")
        return None
    if iv < 1 or iv > UTQ_MAX_READER_VERSION:
        errors.append(
            f"{ctx}: unsupported min_reader_version={iv} (reader supports <= {UTQ_MAX_READER_VERSION})"
        )
    return iv


def _validate_required_features(raw: Any, ctx: str, errors: list[str]) -> list[str]:
    """Validate mandatory `required_features` list (fail closed on any unknown feature)."""
    if raw is None:
        return []
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except Exception as exc:
            errors.append(f"{ctx}: invalid required_features_json: {exc}")
            return []
    if not isinstance(raw, list) or not all(isinstance(x, str) for x in raw):
        errors.append(f"{ctx}: required_features must be a list of strings")
        return []
    unknown = [f for f in raw if f not in UTQ_KNOWN_FEATURES]
    if unknown:
        errors.append(
            f"{ctx}: unsupported mandatory feature(s) in required_features: {unknown} "
            f"(known: {sorted(UTQ_KNOWN_FEATURES)})"
        )
    return list(raw)


def _validate_shard_abi_flags(meta: dict[str, Any], ctx: str, errors: list[str]) -> None:
    """Enforce frozen utq.v1 ABI metadata flags whenever present in shard `__metadata__`."""
    if "rot_out" in meta:
        v = str(meta["rot_out"]).strip().lower()
        if v not in ("0", "false"):
            errors.append(f"{ctx}: unsupported rot_out={meta['rot_out']!r} (utq.v1 requires false/0)")
    if "tail_bite" in meta:
        v = str(meta["tail_bite"]).strip().lower()
        if v not in ("1", "true"):
            errors.append(f"{ctx}: unsupported tail_bite={meta['tail_bite']!r} (utq.v1 requires true/1)")
    if "signs_dtype" in meta and str(meta["signs_dtype"]).strip() != "packed_1bit_u32":
        errors.append(
            f"{ctx}: unsupported signs_dtype={meta['signs_dtype']!r} (utq.v1 requires 'packed_1bit_u32')"
        )
    if "tile_shape" in meta and str(meta["tile_shape"]).strip() != "32x8":
        errors.append(f"{ctx}: unsupported tile_shape={meta['tile_shape']!r} (utq.v1 requires '32x8')")
    if "hadamard_block" in meta:
        try:
            if parse_strict_int(meta["hadamard_block"]) != 128:
                errors.append(f"{ctx}: unsupported hadamard_block={meta['hadamard_block']!r} (expected 128)")
        except ValueError:
            errors.append(f"{ctx}: invalid hadamard_block={meta['hadamard_block']!r}")
    if "scale_factor" in meta:
        try:
            fv = float(str(meta["scale_factor"]).strip())
            if not math.isfinite(fv) or fv != UTQ_SCALE_FACTOR:
                errors.append(
                    f"{ctx}: unsupported scale_factor={meta['scale_factor']!r} (expected 128.0)"
                )
        except ValueError:
            errors.append(f"{ctx}: invalid scale_factor={meta['scale_factor']!r}")


def _validate_orig_shape(
    pfx: str, orig: Any, padded_shape: list[int], errors: list[str]
) -> None:
    if not isinstance(orig, list) or len(orig) != len(padded_shape):
        errors.append(f"{pfx}: orig_shape {orig!r} rank mismatch vs padded {padded_shape}")
        return
    for i, (od, pd) in enumerate(zip(orig, padded_shape)):
        if isinstance(od, bool) or not isinstance(od, int) or od <= 0 or od > pd:
            errors.append(f"{pfx}: orig_shape[{i}]={od!r} out of range (1..{pd})")
            return
    if len(padded_shape) == 3 and orig[0] != padded_shape[0]:
        errors.append(f"{pfx}: MoE orig_shape[0]={orig[0]} != E={padded_shape[0]}")


def verify_utq_safetensors_header(
    hdr: dict[str, Any],
    data_start: int,
    fsize: int,
    *,
    name: str = "shard",
    path: pathlib.Path | None = None,
    strict_utq: bool = True,
    strict_align: bool = False,
) -> dict[str, Any]:
    """Verify safetensors header, zero-gap bounds, version/feature gates, metadata, and UTQ invariants."""
    if not isinstance(hdr, dict):
        raise ValueError(f"{name}: safetensors header must be a JSON object")
    if data_start < 8 or fsize < data_start:
        raise ValueError(f"{name}: invalid safetensors framing (data_start={data_start}, file_size={fsize})")
    payload_len = fsize - data_start
    errors: list[str] = []
    warnings: list[str] = []

    aligned_16kb = (data_start % UTQ_ALIGN) == 0
    if not aligned_16kb:
        msg = f"data_start={data_start} is not 16 KB aligned (recommended for zero-copy mmap)"
        if strict_align:
            errors.append(msg)
        else:
            warnings.append(msg)

    raw_meta = hdr.get("__metadata__", {})
    if not isinstance(raw_meta, dict):
        errors.append(f"{name}: __metadata__ must be a JSON object")
        meta: dict[str, Any] = {}
    else:
        meta = raw_meta
    if "schema_version" in meta and str(meta["schema_version"]).strip() != "utq.v1":
        errors.append(f"{name}: unsupported schema_version={meta['schema_version']!r} (expected 'utq.v1')")
    if "format" in meta:
        fmt_val = str(meta["format"]).strip()
        if fmt_val != "utq.v1" and (strict_utq or fmt_val not in ("pt", "np", "tf", "flax", "mlx", "paddle")):
            errors.append(f"{name}: unsupported format={meta['format']!r} (expected 'utq.v1')")
    if "format_version" in meta:
        try:
            if parse_strict_int(meta["format_version"]) != 1:
                errors.append(f"{name}: unsupported format_version={meta['format_version']!r} (expected 1)")
        except ValueError:
            errors.append(f"{name}: invalid format_version={meta['format_version']!r}")
    min_ver = _parse_min_reader_version(meta.get("min_reader_version"), name, errors)
    req_features: list[str] = []
    if "required_features_json" in meta:
        req_features = _validate_required_features(meta["required_features_json"], name, errors)
    _validate_shard_abi_flags(meta, name, errors)

    has_any_flat = any(k != "__metadata__" and k.endswith(".trellis_flat") for k in hdr)
    has_any_rect = any(k != "__metadata__" and k.endswith(".trellis") for k in hdr)
    if strict_utq:
        mc_raw = meta.get("mul_const")
        if mc_raw is None:
            errors.append("missing required metadata key 'mul_const' (expected 0x6B859E4D)")
        else:
            try:
                if int(str(mc_raw), 0) != UTQ_MUL_CONST:
                    errors.append(f"mul_const={mc_raw} != 0x{UTQ_MUL_CONST:08X}")
            except ValueError:
                errors.append(f"invalid mul_const={mc_raw!r}")
        bo = meta.get("bit_order")
        if bo != UTQ_BIT_ORDER:
            errors.append(f"missing or invalid bit_order={bo!r} (expected {UTQ_BIT_ORDER!r})")
        if (has_any_rect or not has_any_flat) and "codebook_id" not in meta and "codebook_map_json" not in meta:
            errors.append("missing required metadata key 'codebook_id' (or 'codebook_map_json')")

    spans: list[tuple[int, int, str]] = []
    trellis_info: dict[str, tuple[list[int], int]] = {}
    for tname, info in hdr.items():
        if tname == "__metadata__":
            continue
        if not isinstance(info, dict):
            errors.append(f"{tname}: tensor header entry must be a JSON object")
            continue
        dtype = info.get("dtype")
        shape = info.get("shape", [])
        offs = info.get("data_offsets", [])
        if dtype not in DTYPE_ITEMSIZE:
            errors.append(f"{tname}: unknown dtype {dtype!r}")
            continue
        if not isinstance(shape, list) or any(isinstance(d, bool) or not isinstance(d, int) or d < 0 for d in shape):
            errors.append(f"{tname}: invalid tensor shape {shape!r}")
            continue
        if (
            not isinstance(offs, list)
            or len(offs) != 2
            or any(isinstance(x, bool) or not isinstance(x, int) for x in offs)
            or offs[0] < 0
            or offs[0] > offs[1]
            or offs[1] > payload_len
        ):
            errors.append(f"{tname}: invalid data_offsets {offs!r} (payload_len={payload_len})")
            continue
        expected = DTYPE_ITEMSIZE[dtype]
        for d in shape:
            expected *= int(d)
        if offs[1] - offs[0] != expected:
            errors.append(f"{tname}: byte span {offs[1] - offs[0]} != expected {expected}")
        spans.append((offs[0], offs[1], tname))

        if tname.endswith(".trellis"):
            if dtype != "U32" or len(shape) not in (3, 4):
                errors.append(f"{tname}: bad trellis dtype/shape ({dtype}, {shape})")
            else:
                n_rt, n_cb, nw = shape[-3], shape[-2], shape[-1]
                if n_rt <= 0 or n_cb <= 0 or (len(shape) == 4 and shape[0] <= 0):
                    errors.append(f"{tname}: non-positive trellis dimension in {shape}")
                if len(shape) == 4 and shape[0] > 0x7FFFFFFF:
                    errors.append(f"{tname}: expert count E={shape[0]} exceeds INT32_MAX ({0x7FFFFFFF})")
                if n_rt > (0x7FFFFFFF // 32):
                    errors.append(
                        f"{tname}: n_rt={n_rt} exceeds max representable row tiles ({0x7FFFFFFF // 32})"
                    )
                if n_cb > (0x7FFFFFFF // 8):
                    errors.append(
                        f"{tname}: n_cb={n_cb} exceeds max representable col tiles ({0x7FFFFFFF // 8})"
                    )
                if nw % 4 != 0 or not (8 <= nw <= 64):
                    errors.append(f"{tname}: invalid trellis nwords={nw} (bpw_x2 must be 2..16)")
                if (n_cb * 8) % 128 != 0:
                    errors.append(f"{tname}: K={n_cb * 8} not multiple of 128")
                trellis_info[tname.removesuffix(".trellis")] = (shape, nw // 4)
        elif tname.endswith(".scales"):
            sc_pfx = tname.removesuffix(".scales")
            if (f"{sc_pfx}.trellis" in hdr or f"{sc_pfx}.trellis_flat" in hdr) and dtype != "F32":
                errors.append(f"{tname}: scales must be F32, got {dtype}")
        elif tname.endswith(".signs") and dtype != "U32":
            errors.append(f"{tname}: signs must be U32, got {dtype}")

    if str(meta.get("utq_role", "")).strip() == "passthrough" and trellis_info:
        errors.append(f"{name}: shard marked utq_role='passthrough' must not contain .trellis tensors")

    spans.sort()
    cur = 0
    for s, e, tname in spans:
        if s != cur:
            errors.append(f"non-zero-gap or overlap before {tname}: expected offset {cur}, got {s}")
            break
        cur = e
    if cur != payload_len:
        errors.append(f"trailing bytes after last tensor: end={cur}, payload_len={payload_len}")

    su_aliases: dict[str, str] = {}
    if "signs_alias_json" in meta:
        try:
            parsed_aliases = json.loads(meta["signs_alias_json"])
            if not isinstance(parsed_aliases, dict) or not all(
                isinstance(k, str) and isinstance(v, str) and v for k, v in parsed_aliases.items()
            ):
                errors.append("signs_alias_json must decode to a JSON object of non-empty string targets")
            else:
                su_aliases = dict(parsed_aliases)
        except Exception as exc:
            errors.append(f"invalid signs_alias_json: {exc}")

    cb_map: dict[str, int] | None = None
    if "codebook_map_json" in meta:
        try:
            parsed_cb = json.loads(meta["codebook_map_json"])
            if not isinstance(parsed_cb, dict):
                errors.append("codebook_map_json must decode to a JSON object")
            else:
                cb_map = {}
                for k, v in parsed_cb.items():
                    iv = parse_strict_int(v)
                    if iv not in CB_SPECS:
                        errors.append(f"codebook_map_json[{k!r}]={iv} not in {sorted(CB_SPECS)}")
                    cb_map[str(k)] = iv
        except Exception as exc:
            errors.append(f"invalid codebook_map_json: {exc}")

    meta_cb: int | None = None
    if "codebook_id" in meta:
        try:
            meta_cb = parse_strict_int(meta["codebook_id"])
            if meta_cb not in CB_SPECS:
                errors.append(f"codebook_id={meta_cb} not in {sorted(CB_SPECS)}")
        except Exception as exc:
            errors.append(f"invalid codebook_id: {exc}")

    if cb_map is not None and meta_cb is not None:
        for k, iv in cb_map.items():
            if iv != meta_cb:
                errors.append(
                    f"codebook_id={meta_cb} conflicts with codebook_map_json[{k!r}]={iv} "
                    "(multi-codebook shards must omit scalar codebook_id)"
                )

    meta_rate: int | None = None
    if "bpw_x2" in meta:
        try:
            meta_rate = parse_strict_int(meta["bpw_x2"])
            if meta_rate < 2 or meta_rate > 16:
                errors.append(f"bpw_x2={meta_rate} out of range (expected 2..16)")
        except Exception as exc:
            errors.append(f"invalid bpw_x2: {exc}")

    rate_map_meta: dict[str, int] | None = None
    if "bpw_x2_map_json" in meta:
        try:
            parsed_rm = json.loads(meta["bpw_x2_map_json"])
            if not isinstance(parsed_rm, dict):
                errors.append("bpw_x2_map_json must decode to a JSON object")
            else:
                rate_map_meta = {}
                for k, v in parsed_rm.items():
                    rv = parse_strict_int(v)
                    if rv < 2 or rv > 16:
                        errors.append(f"bpw_x2_map_json[{k!r}]={rv} out of range (expected 2..16)")
                    if meta_rate is not None and rv != meta_rate:
                        errors.append(
                            f"bpw_x2={meta_rate} conflicts with bpw_x2_map_json[{k!r}]={rv} "
                            "(mixed-rate shards must omit scalar bpw_x2)"
                        )
                    rate_map_meta[str(k)] = rv
        except Exception as exc:
            errors.append(f"invalid bpw_x2_map_json: {exc}")

    kind_map: dict[str, str] = {}
    if "kind_map_json" in meta:
        try:
            parsed_km = json.loads(meta["kind_map_json"])
            if not isinstance(parsed_km, dict):
                errors.append("kind_map_json must decode to a JSON object")
            else:
                for k, v in parsed_km.items():
                    sv = str(v)
                    if sv not in UTQ_VALID_KINDS:
                        errors.append(f"kind_map_json[{k!r}]={sv!r} not in {sorted(UTQ_VALID_KINDS)}")
                    kind_map[str(k)] = sv
        except Exception as exc:
            errors.append(f"invalid kind_map_json: {exc}")

    orig_shapes: dict[str, Any] = {}
    if "orig_shapes_json" in meta:
        try:
            parsed_os = json.loads(meta["orig_shapes_json"])
            if not isinstance(parsed_os, dict):
                errors.append("orig_shapes_json must decode to a JSON object")
            else:
                orig_shapes = {str(k): v for k, v in parsed_os.items()}
        except Exception as exc:
            errors.append(f"invalid orig_shapes_json: {exc}")

    for pfx, (tshape, rx2) in trellis_info.items():
        if len(tshape) == 4:
            e_dim, n_rt, n_cb, _ = tshape
            padded_shape = [e_dim, n_rt * 32, n_cb * 8]
            exp_srow_shape = [e_dim, n_rt * 32]
            valid_su_shapes = ([n_cb * 8 // 32], [e_dim, n_cb * 8 // 32])
        else:
            n_rt, n_cb, _ = tshape
            padded_shape = [n_rt * 32, n_cb * 8]
            exp_srow_shape = [n_rt * 32]
            valid_su_shapes = ([n_cb * 8 // 32],)

        if pfx in kind_map:
            km = kind_map[pfx]
            if km == "moe" and len(tshape) != 4:
                errors.append(f"{pfx}: kind='moe' requires 4D trellis, got {tshape}")
            elif km in ("dense", "embedding") and len(tshape) != 3:
                errors.append(f"{pfx}: kind={km!r} requires 3D trellis, got {tshape}")

        if pfx in orig_shapes:
            _validate_orig_shape(pfx, orig_shapes[pfx], padded_shape, errors)

        srow_name = f"{pfx}.scales"
        if srow_name not in hdr:
            errors.append(f"{pfx}: missing .scales companion tensor")
        elif hdr[srow_name].get("shape") != exp_srow_shape:
            errors.append(
                f"{srow_name}: shape {hdr[srow_name].get('shape')} != expected {exp_srow_shape}"
            )

        su_direct = f"{pfx}.signs"
        if su_direct in hdr and pfx in su_aliases and su_aliases[pfx] != su_direct:
            errors.append(f"{pfx}: both {su_direct} and conflicting signs_alias_json={su_aliases[pfx]!r} present")
        su_name = su_direct if su_direct in hdr else su_aliases.get(pfx)
        if not su_name or su_name not in hdr:
            errors.append(f"{pfx}: missing .signs companion tensor (and no valid same-shard signs_alias_json target)")
        else:
            su_info = hdr[su_name]
            if su_info.get("dtype") != "U32":
                errors.append(f"{su_name}: referenced signs must be U32, got {su_info.get('dtype')}")
            elif su_info.get("shape") not in valid_su_shapes:
                errors.append(
                    f"{su_name}: referenced signs shape {su_info.get('shape')} not in {valid_su_shapes}"
                )

        if meta_rate is not None and meta_rate != rx2:
            errors.append(f"{pfx}: shard bpw_x2={meta_rate} contradicts trellis width bpw_x2={rx2}")
        if rate_map_meta is not None and pfx in rate_map_meta and rate_map_meta[pfx] != rx2:
            errors.append(f"{pfx}: bpw_x2_map_json={rate_map_meta[pfx]} contradicts trellis width bpw_x2={rx2}")

        if strict_utq:
            if cb_map is not None:
                if pfx not in cb_map:
                    errors.append(f"{pfx}: missing entry in codebook_map_json")
                else:
                    if meta_cb is not None and cb_map[pfx] != meta_cb:
                        errors.append(
                            f"{pfx}: codebook_id={meta_cb} contradicts codebook_map_json={cb_map[pfx]}"
                        )
                    if not valid_bpw_codebook(rx2, cb_map[pfx]):
                        errors.append(
                            f"{pfx}: invalid (bpw_x2={rx2}, codebook_id={cb_map[pfx]}) pairing (no compiled kernel)"
                        )
            elif meta_cb is not None and not valid_bpw_codebook(rx2, meta_cb):
                errors.append(
                    f"{pfx}: invalid (bpw_x2={rx2}, codebook_id={meta_cb}) pairing (no compiled kernel)"
                )

    if path is not None:
        flat_info = verify_per_expert_tensors(
            path=path,
            hdr=hdr,
            data_start=data_start,
            meta=meta,
            min_ver=min_ver,
            req_features=req_features,
            trellis_prefixes=set(trellis_info),
            su_aliases=su_aliases,
            kind_map=kind_map,
            orig_shapes=orig_shapes,
            meta_rate=meta_rate,
            rate_map_meta=rate_map_meta,
            meta_cb=meta_cb,
            cb_map=cb_map,
            validate_orig_shape_fn=_validate_orig_shape,
            errors=errors,
        )
    else:
        flat_info = {}
        flat_set = {k.removesuffix(".trellis_flat") for k in hdr if k != "__metadata__" and k.endswith(".trellis_flat")}
        for k in sorted(hdr):
            if k == "__metadata__":
                continue
            if k.endswith(".expert_bpw_x2"):
                epfx = k.removesuffix(".expert_bpw_x2")
                if epfx not in flat_set:
                    errors.append(f"{epfx}: orphan .expert_bpw_x2 without matching .trellis_flat")
            elif k.endswith(".expert_codebook_id"):
                epfx = k.removesuffix(".expert_codebook_id")
                if epfx not in flat_set:
                    errors.append(f"{epfx}: orphan .expert_codebook_id without matching .trellis_flat")
        if has_any_flat:
            errors.append(f"{name}: header-only verification does not permit .trellis_flat without shard payload")

    has_rate_high = any(r >= 13 for _, r in trellis_info.values()) or any(
        r >= 13 for info in flat_info.values() for r in info["bpw_x2_set"]
    )
    if has_rate_high != (UTQ_FEATURE_RATE_HIGH in req_features):
        errors.append(f"{name}: rate_high in required_features_json must match use of bpw_x2 >= 13")
    if errors:
        raise ValueError(f"UTQ shard verification failed for {path or name}:\n  - " + "\n  - ".join(errors))

    return {
        "ok": True,
        "path": str(path) if path is not None else name,
        "data_start": data_start,
        "aligned_16kb": aligned_16kb,
        "warnings": warnings,
        "file_bytes": fsize,
        "n_tensors": len(spans),
        "n_trellis": len(trellis_info) + len(flat_info),
        "n_trellis_flat": len(flat_info),
        "flat_info": flat_info,
        "has_rate_high": has_rate_high,
        "metadata": meta,
    }


def verify_utq_safetensors(
    path: str | pathlib.Path,
    strict_utq: bool = True,
    strict_align: bool = False,
) -> dict[str, Any]:
    """Verify zero-gap bounds, version/feature gates, metadata, and UTQ tensor invariants.

    Per `SPEC.md` §2, writers SHOULD emit 16 KB-aligned headers, while readers MUST NOT
    reject unaligned shards unless `strict_align=True` is requested (unaligned shards record
    a non-fatal warning in `warnings` and set `aligned_16kb=False`).
    """
    p = pathlib.Path(path)
    hdr, data_start, fsize = read_safetensors_header(p)
    return verify_utq_safetensors_header(
        hdr,
        data_start,
        fsize,
        name=p.name,
        path=p,
        strict_utq=strict_utq,
        strict_align=strict_align,
    )
