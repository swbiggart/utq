# SPDX-License-Identifier: Apache-2.0
"""Official FP8 PLE (`F8_E4M3` + `weight_scale`) staging and fail-closed verification helpers."""
from __future__ import annotations

import json
import pathlib
import re
from typing import Any

from .._core.model_specs import is_replaced_by_utq
from .._core.overlay import base_manifest_sha256
from .._core.paths import (
    assert_contained_file,
    assert_safe_output_dir,
    assert_safe_output_file,
    atomic_write_binary_stream,
    read_safetensors_header,
    require_safe_rel_path,
    validate_safe_rel_path,
)
from .._core.shard_prov import link_or_copy_atomic
from .constants import (
    UTQ_ALIGN,
    UTQ_MAX_PASSTHROUGH_SHARD_BYTES,
    UTQ_MIN_READER_VERSION,
)
from .notices import _make_file_range_streamer
from .writer import TensorWriteSpec, write_aligned_safetensors_streaming

PLE_NGRAM_SUBSTR = ".ple.ple_embedding.ngram_embedding."
_PLE_SHARD_RX = re.compile(r"^(.+\.ple\.ple_embedding\.ngram_embedding)\.shard_(\d+)\.weight$")
_PLE_SHARD_SCALE_RX = re.compile(r"^(.+\.ple\.ple_embedding\.ngram_embedding)\.shard_(\d+)\.weight_scale$")
_PLE_SCALE_RX = re.compile(r"^(.+\.ple\.ple_embedding\.ngram_embedding)\.(weight_scale(?:_inv|_2)?)$")
_PLE_UNSHARDED_RX = re.compile(r"^(.+\.ple\.ple_embedding\.ngram_embedding)\.weight$")
_FLOAT_SCALE_DTYPES: frozenset[str] = frozenset({"BF16", "F16", "F32"})
_FLOAT_PLE_DTYPES: frozenset[str] = frozenset({"BF16", "F16", "F32"})
_HEX64_RX = re.compile(r"[0-9a-f]{64}")


def is_ple_ngram_tensor_key(name: str) -> bool:
    """Return True iff `name` is a PLE N-gram embedding table shard, weight, or companion scale."""
    if PLE_NGRAM_SUBSTR not in name:
        return False
    return bool(
        _PLE_SHARD_RX.match(name)
        or _PLE_SHARD_SCALE_RX.match(name)
        or _PLE_SCALE_RX.match(name)
        or _PLE_UNSHARDED_RX.match(name)
    )


def extract_ple_embedding_dtype_from_config(cfg: dict[str, Any] | None) -> str | None:
    """Read `ple_embedding_dtype` from `text_config` (preferred) or top-level `config.json`."""
    if not isinstance(cfg, dict):
        return None
    text_cfg = cfg.get("text_config")
    if isinstance(text_cfg, dict) and text_cfg.get("ple_embedding_dtype") is not None:
        raw = str(text_cfg["ple_embedding_dtype"]).strip()
        return raw or None
    if cfg.get("ple_embedding_dtype") is not None:
        raw = str(cfg["ple_embedding_dtype"]).strip()
        return raw or None
    return None


def stamp_ple_embedding_dtype_in_config(cfg: dict[str, Any], ple_embedding_dtype: str) -> None:
    """Stamp `ple_embedding_dtype` into `config.json` (`text_config` when present, else top-level)."""
    if isinstance(cfg.get("text_config"), dict):
        cfg["text_config"]["ple_embedding_dtype"] = str(ple_embedding_dtype)
    else:
        cfg["ple_embedding_dtype"] = str(ple_embedding_dtype)


def _scan_dir_shard_keys(src_dir: pathlib.Path, ctx: str) -> dict[str, list[str]]:
    """Map safe relative `.safetensors` filename -> sorted tensor keys in `src_dir`."""
    idx_p = assert_contained_file(src_dir, "model.safetensors.index.json", ctx)
    shard_to_keys: dict[str, list[str]] = {}
    if idx_p is not None:
        wmap = json.loads(idx_p.read_text(encoding="utf-8")).get("weight_map", {})
        if isinstance(wmap, dict) and wmap:
            for k, sname in sorted(wmap.items()):
                shard_to_keys.setdefault(str(sname), []).append(str(k))
            return shard_to_keys
    for sp in sorted(src_dir.glob("*.safetensors")):
        safe_sp = require_safe_rel_path(src_dir, sp.name, ctx)
        hdr, _, _ = read_safetensors_header(safe_sp)
        shard_to_keys[safe_sp.name] = sorted(k for k in hdr if k != "__metadata__")
    return shard_to_keys


def _collect_base_ple_shapes(base_dir: pathlib.Path) -> dict[str, list[int]]:
    """Collect expected shapes of any PLE N-gram weight shards present in `base_dir`."""
    shard_to_keys = _scan_dir_shard_keys(base_dir, "ple_dir_base_scan")
    shapes: dict[str, list[int]] = {}
    for sname, keys in sorted(shard_to_keys.items()):
        ple_keys = [k for k in keys if _PLE_SHARD_RX.match(k) or _PLE_UNSHARDED_RX.match(k)]
        if not ple_keys:
            continue
        sp = require_safe_rel_path(base_dir, sname, "ple_dir_base_scan")
        if not sp.is_file():
            continue
        hdr, _, _ = read_safetensors_header(sp)
        for k in ple_keys:
            info = hdr.get(k)
            if isinstance(info, dict) and isinstance(info.get("shape"), list):
                shapes[k] = [int(d) for d in info["shape"]]
    return shapes


def _validate_ple_group_headers(
    ple_tensors: dict[str, dict[str, Any]],
    *,
    expected_split_parts: int | None,
    declared_ple_dtype: str | None,
    errors: list[str],
) -> str | None:
    """Validate contiguous PLE shards, uniform dtype, and required `weight_scale` for FP8."""
    sharded: dict[str, dict[int, tuple[str, dict[str, Any]]]] = {}
    shard_scales: dict[str, dict[int, dict[str, Any]]] = {}
    scales: dict[str, dict[str, dict[str, Any]]] = {}
    unsharded: dict[str, dict[str, Any]] = {}

    for tname, tinfo in sorted(ple_tensors.items()):
        m_sh = _PLE_SHARD_RX.match(tname)
        if m_sh is not None:
            pfx, idx = m_sh.group(1), int(m_sh.group(2))
            grp = sharded.setdefault(pfx, {})
            if idx in grp:
                errors.append(f"duplicate PLE shard index {idx} under {pfx!r}")
            grp[idx] = (tname, tinfo)
            continue
        m_sh_sc = _PLE_SHARD_SCALE_RX.match(tname)
        if m_sh_sc is not None:
            shard_scales.setdefault(m_sh_sc.group(1), {})[int(m_sh_sc.group(2))] = tinfo
            continue
        m_sc = _PLE_SCALE_RX.match(tname)
        if m_sc is not None:
            scales.setdefault(m_sc.group(1), {})[m_sc.group(2)] = tinfo
            continue
        m_un = _PLE_UNSHARDED_RX.match(tname)
        if m_un is not None:
            unsharded[m_un.group(1)] = tinfo

    all_prefixes = sorted(set(sharded) | set(shard_scales) | set(scales) | set(unsharded))
    if not all_prefixes:
        if declared_ple_dtype in ("float8_e4m3fn", "nf4_gs64"):
            errors.append(
                f"config declares ple_embedding_dtype={declared_ple_dtype!r} but no PLE N-gram tensors are present"
            )
        return None

    inferred_dtypes: set[str] = set()
    for pfx in all_prefixes:
        grp = sharded.get(pfx, {})
        sc_map = scales.get(pfx, {})
        if not grp and pfx not in unsharded:
            errors.append(f"orphan PLE scale tensor(s) {sorted(sc_map)} without matching PLE shards under {pfx!r}")
            continue
        if grp and pfx in unsharded:
            errors.append(
                f"ambiguous PLE layout under {pfx!r}: both sharded (shard_*) and unsharded (.weight) tensors present"
            )
            continue
        weight_entries: list[tuple[str, dict[str, Any]]]
        if grp:
            ids = sorted(grp.keys())
            if ids != list(range(len(ids))):
                errors.append(
                    f"PLE shards under {pfx!r} are non-contiguous: got {ids[:8]}..{ids[-2:]} "
                    f"(expected 0..{len(ids) - 1})"
                )
            if expected_split_parts is not None and len(ids) != expected_split_parts:
                errors.append(
                    f"PLE shard count mismatch under {pfx!r}: found {len(ids)} shard(s), "
                    f"config split_ngram_parts={expected_split_parts}"
                )
            weight_entries = [grp[i] for i in ids]
            dtypes = {str(info.get("dtype") or "") for _, info in weight_entries}
            if len(dtypes) != 1:
                errors.append(f"mixed PLE shard dtypes under {pfx!r}: {sorted(dtypes)}")
                continue
            dt = next(iter(dtypes))
        else:
            weight_entries = [(f"{pfx}.weight", unsharded[pfx])]
            dt = str(unsharded[pfx].get("dtype") or "")

        embed_widths: set[int] = set()
        for tname, tinfo in weight_entries:
            tsh = tinfo.get("shape")
            if (
                not isinstance(tsh, list)
                or len(tsh) != 2
                or any(not isinstance(d, int) or isinstance(d, bool) or d <= 0 for d in tsh)
            ):
                errors.append(
                    f"PLE weight tensor {tname!r} must have a 2D positive shape [rows, dim], got {tsh!r}"
                )
            else:
                embed_widths.add(int(tsh[1]))
        if len(embed_widths) > 1:
            errors.append(f"inconsistent PLE shard embedding widths under {pfx!r}: {sorted(embed_widths)}")

        if dt == "F8_E4M3":
            inferred_dtypes.add("float8_e4m3fn")
            if shard_scales.get(pfx):
                errors.append(f"FP8 PLE under {pfx!r} has competing per-shard scale(s); only global weight_scale allowed")
            extra_scales = sorted(k for k in sc_map if k != "weight_scale")
            if extra_scales:
                errors.append(
                    f"FP8 PLE under {pfx!r} has competing/unsupported scale tensor(s) {extra_scales}; "
                    "only canonical 'weight_scale' is allowed"
                )
            w_sc = sc_map.get("weight_scale")
            if w_sc is None:
                errors.append(
                    f"FP8 PLE under {pfx!r} is missing required companion tensor '{pfx}.weight_scale'"
                )
            else:
                sc_dt = str(w_sc.get("dtype") or "")
                sc_sh = w_sc.get("shape")
                if sc_dt not in _FLOAT_SCALE_DTYPES:
                    errors.append(
                        f"FP8 PLE scale '{pfx}.weight_scale' has unsupported dtype {sc_dt!r} "
                        f"(expected one of {sorted(_FLOAT_SCALE_DTYPES)})"
                    )
                if not isinstance(sc_sh, list) or sc_sh not in ([], [1]):
                    errors.append(
                        f"FP8 PLE scale '{pfx}.weight_scale' must be scalar ([] or [1]), got shape {sc_sh!r}"
                    )
        elif dt == "U8":
            inferred_dtypes.add("nf4_gs64")
            sh_sc_map = shard_scales.get(pfx, {})
            if grp:
                if sc_map:
                    errors.append(f"NF4 sharded PLE under {pfx!r} has competing unsharded scale(s): {sorted(sc_map)}")
                extra_sc_ids = sorted(set(sh_sc_map) - set(grp))
                if extra_sc_ids:
                    errors.append(f"NF4 PLE under {pfx!r} has orphan shard scale index(es): {extra_sc_ids}")
                for sidx, (tname, tinfo) in sorted(grp.items()):
                    tsh = tinfo.get("shape") or []
                    sc_info = sh_sc_map.get(sidx)
                    if sc_info is None:
                        errors.append(f"NF4 PLE shard {tname!r} missing companion weight_scale")
                    elif len(tsh) == 2 and (tsh[1] < 32 or (tsh[1] % 32) != 0 or str(sc_info.get("dtype")) != "F16" or sc_info.get("shape") != [tsh[0], tsh[1] // 32]):
                        errors.append(f"NF4 PLE shard scale {pfx}.shard_{sidx}.weight_scale invalid shape/dtype")
            else:
                if sh_sc_map or any(k != "weight_scale" for k in sc_map):
                    errors.append(f"NF4 unsharded PLE under {pfx!r} has competing/extra scale tensor(s)")
                w_sc = sc_map.get("weight_scale")
                tsh = unsharded[pfx].get("shape") or []
                if w_sc is None or len(tsh) != 2 or tsh[1] < 32 or (tsh[1] % 32) != 0 or str(w_sc.get("dtype")) != "F16" or w_sc.get("shape") != [tsh[0], tsh[1] // 32]:
                    errors.append(f"NF4 PLE unsharded {pfx!r} missing or invalid F16 weight_scale")
        elif dt in _FLOAT_PLE_DTYPES:
            inferred_dtypes.add(dt.lower())
            if sc_map or shard_scales.get(pfx):
                errors.append(
                    f"floating-point ({dt}) PLE under {pfx!r} has unexpected scale tensor(s): {sorted(sc_map)}"
                )
        else:
            errors.append(f"unsupported PLE N-gram dtype {dt!r} under {pfx!r}")

    if len(inferred_dtypes) > 1:
        errors.append(f"inconsistent PLE embedding dtypes across layers: {sorted(inferred_dtypes)}")
        return None
    inferred = next(iter(inferred_dtypes), None)
    if inferred in ("float8_e4m3fn", "nf4_gs64") and declared_ple_dtype != inferred:
        errors.append(
            f"PLE shards have dtype {inferred!r}, but config.json ple_embedding_dtype={declared_ple_dtype!r}"
        )
    elif inferred is not None and inferred not in ("float8_e4m3fn", "nf4_gs64") and declared_ple_dtype in ("float8_e4m3fn", "nf4_gs64"):
        errors.append(
            f"config.json declares ple_embedding_dtype={declared_ple_dtype!r}, "
            f"but PLE shards on disk have dtype {inferred!r}"
        )
    return inferred


def stage_ple_override_shards(
    *,
    base_dir: pathlib.Path,
    ple_dir: pathlib.Path,
    out_dir: pathlib.Path,
    quantized_prefixes: set[str],
    utq_shard_names: set[str],
    max_shard_bytes: int = UTQ_MAX_PASSTHROUGH_SHARD_BYTES,
) -> dict[str, Any]:
    """Preserve pure PLE shards byte-for-byte and stream mixed-file PLE tail shards into `out_dir`."""
    if not ple_dir.is_dir():
        raise FileNotFoundError(f"--ple-dir directory does not exist: {ple_dir}")
    if ple_dir.resolve() == out_dir.resolve():
        raise ValueError("--ple-dir and target directory must be distinct directories")
    if int(max_shard_bytes) <= 0:
        raise ValueError(f"max_shard_bytes must be positive, got {max_shard_bytes}")

    ple_hdr_sha = base_manifest_sha256(ple_dir)
    ple_cfg_p = assert_contained_file(ple_dir, "config.json", "ple_dir")
    ple_cfg: dict[str, Any] = {}
    if ple_cfg_p is not None:
        parsed = json.loads(ple_cfg_p.read_text(encoding="utf-8"))
        if isinstance(parsed, dict):
            ple_cfg = parsed
    cfg_ple_dtype = extract_ple_embedding_dtype_from_config(ple_cfg)

    base_cfg_p = assert_contained_file(base_dir, "config.json", "ple_dir_base")
    expected_split: int | None = None
    if base_cfg_p is not None:
        bcfg = json.loads(base_cfg_p.read_text(encoding="utf-8"))
        if isinstance(bcfg, dict):
            tc = bcfg.get("text_config") if isinstance(bcfg.get("text_config"), dict) else bcfg
            raw_sp = tc.get("split_ngram_parts")
            if isinstance(raw_sp, int) and not isinstance(raw_sp, bool) and raw_sp > 0:
                expected_split = raw_sp

    base_ple_shapes = _collect_base_ple_shapes(base_dir)
    shard_to_keys = _scan_dir_shard_keys(ple_dir, "ple_dir")

    pure_files: list[tuple[str, pathlib.Path, list[str]]] = []
    mixed_specs: list[TensorWriteSpec] = []
    ple_tensor_headers: dict[str, dict[str, Any]] = {}

    for sname in sorted(shard_to_keys):
        v_errs: list[str] = []
        sp = validate_safe_rel_path(ple_dir, sname, "ple_dir", v_errs)
        if sp is None:
            raise ValueError("; ".join(v_errs))
        if not sp.is_file():
            raise FileNotFoundError(f"PLE source shard missing: {sp}")
        hdr, data_start, _ = read_safetensors_header(sp)
        all_keys = [k for k in hdr if k != "__metadata__"]
        ple_keys = [k for k in all_keys if is_ple_ngram_tensor_key(k)]
        if not ple_keys:
            continue

        for tk in ple_keys:
            if is_replaced_by_utq(tk, quantized_prefixes):
                raise ValueError(f"--ple-dir tensor {tk!r} conflicts with a UTQ-quantized prefix")
            if tk in ple_tensor_headers:
                raise ValueError(f"--ple-dir contains duplicate PLE tensor {tk!r}")
            ple_tensor_headers[tk] = hdr[tk]

        if len(ple_keys) == len(all_keys):
            if "/" in sname or "\\" in sname:
                raise ValueError(f"--ple-dir pure PLE shard must be a flat filename, got {sname!r}")
            pure_files.append((sname, sp, sorted(ple_keys)))
        else:
            ordered: list[tuple[int, TensorWriteSpec]] = []
            for tk in ple_keys:
                tinfo = hdr[tk]
                offs = tinfo["data_offsets"]
                start_off, end_off = int(offs[0]), int(offs[1])
                ordered.append(
                    (
                        start_off,
                        TensorWriteSpec(
                            name=tk,
                            dtype=str(tinfo["dtype"]),
                            shape=[int(d) for d in tinfo["shape"]],
                            source=_make_file_range_streamer(sp, data_start + start_off, end_off - start_off),
                        ),
                    )
                )
            ordered.sort(key=lambda item: item[0])
            mixed_specs.extend(spec for _, spec in ordered)

    if not ple_tensor_headers:
        raise ValueError(f"--ple-dir {ple_dir} contains no PLE N-gram embedding tensors")

    # Infer whether source PLE is FP8 or NF4 before strict validation
    has_fp8_ple = any(
        (_PLE_SHARD_RX.match(k) or _PLE_UNSHARDED_RX.match(k)) and str(v.get("dtype")) == "F8_E4M3"
        for k, v in ple_tensor_headers.items()
    )
    has_nf4_ple = any(
        (_PLE_SHARD_RX.match(k) or _PLE_UNSHARDED_RX.match(k)) and str(v.get("dtype")) == "U8"
        for k, v in ple_tensor_headers.items()
    )
    eff_ple_dtype = cfg_ple_dtype or ("nf4_gs64" if has_nf4_ple else ("float8_e4m3fn" if has_fp8_ple else None))

    v_errs_ple: list[str] = []
    _validate_ple_group_headers(
        ple_tensor_headers,
        expected_split_parts=expected_split,
        declared_ple_dtype=eff_ple_dtype,
        errors=v_errs_ple,
    )
    if v_errs_ple:
        raise ValueError(f"Invalid --ple-dir {ple_dir}:\n  - " + "\n  - ".join(v_errs_ple))

    for bk, bshape in sorted(base_ple_shapes.items()):
        pinfo = ple_tensor_headers.get(bk)
        if pinfo is None:
            raise ValueError(f"--ple-dir {ple_dir} is missing base PLE shard {bk!r}")
        pshape = [int(d) for d in pinfo.get("shape", [])]
        exp_shape = [bshape[0], bshape[1] // 2] if eff_ple_dtype == "nf4_gs64" and len(bshape) == 2 else bshape
        if pshape != exp_shape:
            raise ValueError(
                f"--ple-dir {ple_dir} shape mismatch on {bk!r}: ple_dir has {pshape}, expected {exp_shape}"
            )

    emitted_records: list[tuple[pathlib.Path, list[str], bool]] = []
    verbatim_names: list[str] = []
    used_out_names: set[str] = set(utq_shard_names)
    for idx, (sname, src_sp, keys) in enumerate(pure_files, start=1):
        out_name = sname
        if out_name in used_out_names or out_name.startswith(("model-utq-passthrough", "model-utq-ple-")):
            stem = "ple-donor" if len(pure_files) == 1 else f"ple-donor-{idx:05d}-of-{len(pure_files):05d}"
            out_name = f"{stem}.safetensors"
            while out_name in used_out_names:
                out_name = f"{stem}-r{idx}.safetensors"
        used_out_names.add(out_name)
        dst_p = out_dir / out_name
        link_or_copy_atomic(src_sp.resolve(), dst_p)
        emitted_records.append((dst_p, keys, True))
        verbatim_names.append(out_name)

    tail_stem = "model-utq-ple-fp8-tail" if eff_ple_dtype == "float8_e4m3fn" else "model-utq-ple-tail"
    emitted_tail_names: set[str] = set()
    if mixed_specs:
        bins: list[list[TensorWriteSpec]] = []
        cur_bin: list[TensorWriteSpec] = []
        cur_bytes = 0
        for spec in mixed_specs:
            nb = spec.nbytes
            if cur_bin and cur_bytes + nb > max_shard_bytes:
                bins.append(cur_bin)
                cur_bin = []
                cur_bytes = 0
            cur_bin.append(spec)
            cur_bytes += nb
        if cur_bin:
            bins.append(cur_bin)

        meta: dict[str, str] = {
            "schema_version": "utq.v1",
            "min_reader_version": str(UTQ_MIN_READER_VERSION),
            "utq_role": "passthrough",
            "ple_source_manifest_sha256": ple_hdr_sha,
        }
        n_bins = len(bins)
        for idx, bspecs in enumerate(bins, start=1):
            fname = (
                f"{tail_stem}.safetensors"
                if n_bins == 1
                else f"{tail_stem}-{idx:05d}-of-{n_bins:05d}.safetensors"
            )
            out_path = out_dir / fname
            write_aligned_safetensors_streaming(out_path, bspecs, metadata=meta, align=UTQ_ALIGN)
            emitted_records.append((out_path, sorted(s.name for s in bspecs), False))
            emitted_tail_names.add(fname)

    for old_tail in sorted(out_dir.glob("model-utq-ple-*.safetensors")):
        if old_tail.name not in emitted_tail_names:
            old_tail.unlink(missing_ok=True)

    return {
        "ple_source_manifest_sha256": ple_hdr_sha,
        "ple_embedding_dtype": eff_ple_dtype,
        "verbatim_passthrough_shards": sorted(verbatim_names),
        "emitted_records": emitted_records,
    }


def validate_verbatim_ple_shards_precheck(
    cfg: dict[str, Any],
    passthrough_set: set[str],
    shard_headers: dict[str, dict[str, Any]],
    errors: list[str],
) -> set[str]:
    """Return validated verbatim pure-PLE passthrough shard names (fail closed on abuse)."""
    raw_verb = cfg.get("verbatim_passthrough_shards")
    if raw_verb is None:
        return set()
    if not isinstance(raw_verb, list) or not all(isinstance(s, str) and s for s in raw_verb):
        errors.append("utq_config.json: 'verbatim_passthrough_shards' must be a list of non-empty strings")
        return set()
    if len(raw_verb) != len(set(raw_verb)):
        errors.append("utq_config.json: 'verbatim_passthrough_shards' contains duplicate entries")

    validated: set[str] = set()
    for sname in raw_verb:
        if sname not in passthrough_set:
            errors.append(
                f"utq_config.json: verbatim_passthrough_shards entry {sname!r} is not a passthrough shard"
            )
            continue
        hdr = shard_headers.get(sname)
        if hdr is None:
            continue
        keys = [k for k in hdr if k != "__metadata__"]
        if not keys or not all(is_ple_ngram_tensor_key(k) for k in keys):
            errors.append(
                f"{sname}: verbatim_passthrough_shards entry must contain only PLE N-gram tensors"
            )
            continue
        validated.add(sname)
    return validated


def validate_complete_ple_invariants(
    *,
    cfg: dict[str, Any],
    mdir: pathlib.Path,
    passthrough_set: set[str],
    shard_headers: dict[str, dict[str, Any]],
    errors: list[str],
) -> None:
    """Enforce fail-closed BF16-PLE and FP8-PLE shard/scale/config consistency on complete checkpoints."""
    raw_ple_sha = cfg.get("ple_source_manifest_sha256")
    if raw_ple_sha is not None and (not isinstance(raw_ple_sha, str) or not _HEX64_RX.fullmatch(raw_ple_sha)):
        errors.append(
            f"utq_config.json: invalid 64-hex ple_source_manifest_sha256={raw_ple_sha!r}"
        )

    mcfg_p = assert_contained_file(mdir, "config.json", "verify_utq_dir")
    mcfg: dict[str, Any] = {}
    if mcfg_p is not None:
        try:
            parsed = json.loads(mcfg_p.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                mcfg = parsed
        except Exception:
            mcfg = {}

    cfg_ple_dtype = extract_ple_embedding_dtype_from_config(mcfg)
    utq_ple_dtype = cfg.get("ple_embedding_dtype")
    if utq_ple_dtype is not None:
        if not isinstance(utq_ple_dtype, str) or not utq_ple_dtype.strip():
            errors.append(f"utq_config.json: invalid ple_embedding_dtype={utq_ple_dtype!r}")
        elif utq_ple_dtype.strip() != cfg_ple_dtype:
            errors.append(
                f"utq_config.json ple_embedding_dtype={utq_ple_dtype!r} conflicts with "
                f"config.json ple_embedding_dtype={cfg_ple_dtype!r}"
            )

    text_cfg = mcfg.get("text_config") if isinstance(mcfg.get("text_config"), dict) else mcfg
    raw_sp = text_cfg.get("split_ngram_parts") if isinstance(text_cfg, dict) else None
    expected_split = raw_sp if (isinstance(raw_sp, int) and not isinstance(raw_sp, bool) and raw_sp > 0) else None

    ple_tensors: dict[str, dict[str, Any]] = {}
    for ps in sorted(passthrough_set):
        hdr = shard_headers.get(ps)
        if not hdr:
            continue
        for k, v in hdr.items():
            if k != "__metadata__" and is_ple_ngram_tensor_key(k) and isinstance(v, dict):
                ple_tensors[k] = v

    inferred = _validate_ple_group_headers(
        ple_tensors,
        expected_split_parts=expected_split,
        declared_ple_dtype=cfg_ple_dtype,
        errors=errors,
    )
    if inferred == "nf4_gs64" and (not isinstance(utq_ple_dtype, str) or utq_ple_dtype.strip() != "nf4_gs64"):
        errors.append(
            f"NF4 PLE shards present on disk require utq_config.json ple_embedding_dtype='nf4_gs64', got {utq_ple_dtype!r}"
        )


def _is_notice_filename(name: str) -> bool:
    u = name.upper()
    return u.startswith(("LICENSE", "NOTICE", "THIRD_PARTY_NOTICES")) or u == "MODEL_LICENSE"


def bundle_ple_donor_notices(
    ple_dir: str | pathlib.Path, out_dir: str | pathlib.Path, existing_notices: list[str] | None = None
) -> list[str]:
    """Preserve any distinct upstream LICENSE*/NOTICE*/THIRD_PARTY_NOTICES* files from `--ple-dir`."""
    src, dst = pathlib.Path(ple_dir), assert_safe_output_dir(pathlib.Path(out_dir), "bundle_ple_donor_notices")
    existing_blobs: set[bytes] = set()
    for name in existing_notices or ():
        p = assert_contained_file(dst, name, "bundle_ple_donor_notices")
        if p is not None and p.is_file():
            existing_blobs.add(p.read_bytes())
    added: list[str] = []
    for cand in sorted(src.iterdir()):
        if not cand.is_file() or not _is_notice_filename(cand.name):
            continue
        safe_src = assert_contained_file(src, cand.name, "bundle_ple_donor_notices")
        if safe_src is None or (blob := safe_src.read_bytes()) in existing_blobs:
            continue
        target_name = cand.name if not (dst / cand.name).exists() else f"PLE_{cand.name}"
        target_p = assert_safe_output_file(dst / target_name, "bundle_ple_donor_notices", root=dst)
        atomic_write_binary_stream(target_p, "bundle_ple_donor_notices", lambda fh, b=blob: fh.write(b), root=dst)
        existing_blobs.add(blob)
        added.append(target_name)
    return added


__all__ = [
    "PLE_NGRAM_SUBSTR", "bundle_ple_donor_notices", "extract_ple_embedding_dtype_from_config",
    "is_ple_ngram_tensor_key", "stage_ple_override_shards", "stamp_ple_embedding_dtype_in_config",
    "validate_complete_ple_invariants", "validate_verbatim_ple_shards_precheck",
]
