#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Header-repack migration tool for legacy `utq.v1` wire names (pure Python 3.9+ stdlib).

Streams raw tensor payloads with zero re-quantization while renaming legacy `.safetensors`
tensor suffixes and metadata keys to the canonical `utq.v1` wire contract:
  - `*.s_u` -> `*.signs`, `*.s_row` -> `*.scales`
  - `s_u_alias` / `s_u_alias_json` -> `signs_alias` / `signs_alias_json`
  - `s_u_dtype` -> `signs_dtype` (`"packed_1bit_u32"`)
  - `s_row_scale_factor` -> `scale_factor` (`128.0`)
  - `rate_x2` / `rate_map_json` -> `bpw_x2` / `bpw_x2_map_json`
  - `projection_rates_x2` / `mixed_projection_rates` -> `projection_bpw_x2` / `mixed_projection_bpw`
  - `required_features`: `"packed_1bit_u32_su"` -> `"packed_1bit_u32_signs"`
  - `codebooks`: `wrl{128,512,1024}_i8` -> `gauss{128,512,1024}_i8`
  - Optional overlay sibling directory `base_non_experts/` -> `base_weights/`

Validates source manifests and existing `shard_sha256` digests before staging into a sibling
temporary directory, verifies the complete staged output strictly (`strict_align=True`,
`verify_hashes=True`), and publishes transactionally only on success.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import shutil
import sys
import tempfile
from typing import Any

_UTQ_ROOT = pathlib.Path(__file__).resolve().parents[1]
_UTQ_PY = str(_UTQ_ROOT / "python")
if _UTQ_PY not in sys.path:
    sys.path.insert(0, _UTQ_PY)

from utq._core.compat import compute_model_compat_fingerprint  # noqa: E402
from utq._core.overlay import complete_base_manifest_sha256  # noqa: E402
from utq._core.paths import read_safetensors_header, write_json_atomic  # noqa: E402
from utq.pack import (  # noqa: E402
    UTQ_ALIGN,
    UTQ_STREAM_CHUNK,
    TensorWriteSpec,
    verify_utq_dir,
    write_aligned_safetensors_streaming,
)

_CODEBOOK_RENAME: dict[str, str] = {
    "wrl128_i8": "gauss128_i8",
    "wrl512_i8": "gauss512_i8",
    "wrl1024_i8": "gauss1024_i8",
}

_LEGACY_SIGNS_SUFFIX = ".s_u"
_LEGACY_SCALES_SUFFIX = ".s_row"
_LEGACY_RATE_X2_SUFFIX = ".expert_rate_x2"
_LEGACY_CB_ID_SUFFIX = ".expert_cb_id"
_HEX64_RE = re.compile(r"[0-9a-fA-F]{64}")
_DARWIN_OS_ROOT_ALIASES = frozenset({"/tmp", "/var", "/etc"})

_LEGACY_KEY_MAP: dict[str, str] = {
    "rate_x2": "bpw_x2",
    "rate_x2_set": "bpw_x2_set",
    "cb_id": "codebook_id",
    "projection_rates_x2": "projection_bpw_x2",
    "mixed_projection_rates": "mixed_projection_bpw",
    "s_u_alias": "signs_alias",
    "s_u_dtype": "signs_dtype",
    "s_row_scale_factor": "scale_factor",
    "base_non_experts_manifest_sha256": "base_weights_manifest_sha256",
}


def _rename_tensor_key(name: str) -> str:
    if name.endswith(_LEGACY_SIGNS_SUFFIX):
        return name.removesuffix(_LEGACY_SIGNS_SUFFIX) + ".signs"
    if name.endswith(_LEGACY_SCALES_SUFFIX):
        return name.removesuffix(_LEGACY_SCALES_SUFFIX) + ".scales"
    if name.endswith(_LEGACY_RATE_X2_SUFFIX):
        return name.removesuffix(_LEGACY_RATE_X2_SUFFIX) + ".expert_bpw_x2"
    if name.endswith(_LEGACY_CB_ID_SUFFIX):
        return name.removesuffix(_LEGACY_CB_ID_SUFFIX) + ".expert_codebook_id"
    return name


def _rename_alias_target(target: str) -> str:
    if target.endswith(_LEGACY_SIGNS_SUFFIX):
        return target.removesuffix(_LEGACY_SIGNS_SUFFIX) + ".signs"
    return target


def _rename_signs_alias_value(val: Any) -> Any:
    if isinstance(val, str):
        return _rename_alias_target(val)
    if isinstance(val, dict):
        return {str(ak): (_rename_alias_target(av) if isinstance(av, str) else av) for ak, av in val.items()}
    return val


def _rename_features_list(feats: list[Any]) -> list[str]:
    out: list[str] = []
    for f in feats:
        sf = str(f)
        if sf == "packed_1bit_u32_su":
            sf = "packed_1bit_u32_signs"
        elif sf == "per_expert_rates":
            sf = "per_expert_bpw"
        if sf not in out:
            out.append(sf)
    return out


def _migrate_legacy_keys_recursive(obj: Any) -> Any:
    """Recursively translate legacy wire/metadata keys and `.s_u` alias values."""
    if isinstance(obj, list):
        return [_migrate_legacy_keys_recursive(item) for item in obj]
    if isinstance(obj, dict):
        migrated: dict[str, Any] = {}
        for k, v in obj.items():
            nv = _migrate_legacy_keys_recursive(v)
            target_k = _LEGACY_KEY_MAP.get(k, k)
            if target_k == "signs_alias":
                nv = _rename_signs_alias_value(nv)
            elif target_k == "required_features" and isinstance(nv, list):
                nv = _rename_features_list(nv)
            elif target_k == "codebooks" and isinstance(nv, dict):
                nv = {str(ck): _CODEBOOK_RENAME.get(str(cv), str(cv)) for ck, cv in nv.items()}
            if target_k != k and target_k in obj:
                continue
            migrated[target_k] = nv
        return migrated
    return obj


def _remap_shard_metadata(meta: dict[str, Any]) -> dict[str, str]:
    """Translate legacy shard `__metadata__` keys/values into canonical `utq.v1` wire names."""
    out: dict[str, str] = {}
    for k, v in meta.items():
        sv = str(v)
        if k == "rate_x2":
            if "bpw_x2" not in meta:
                out["bpw_x2"] = sv
        elif k == "rate_x2_set":
            if "bpw_x2_set" not in meta:
                out["bpw_x2_set"] = sv
        elif k == "cb_id":
            if "codebook_id" not in meta:
                out["codebook_id"] = sv
        elif k == "rate_map_json":
            if "bpw_x2_map_json" not in meta:
                out["bpw_x2_map_json"] = sv
        elif k in ("s_u_alias_json", "signs_alias_json"):
            if k == "s_u_alias_json" and "signs_alias_json" in meta:
                continue
            parsed = json.loads(sv)
            if isinstance(parsed, dict):
                remapped = {str(ak): _rename_alias_target(str(av)) for ak, av in parsed.items()}
                out["signs_alias_json"] = json.dumps(remapped, separators=(",", ":"))
            else:
                out["signs_alias_json"] = sv
        elif k == "s_u_dtype":
            if "signs_dtype" not in meta:
                out["signs_dtype"] = sv
        elif k == "s_row_scale_factor":
            if "scale_factor" not in meta:
                out["scale_factor"] = sv
        elif k == "required_features_json":
            parsed = json.loads(sv)
            if isinstance(parsed, list):
                out["required_features_json"] = json.dumps(
                    _rename_features_list(parsed), separators=(",", ":")
                )
            else:
                out["required_features_json"] = sv
        elif k == "targets_json":
            try:
                parsed = json.loads(sv)
                out["targets_json"] = json.dumps(
                    _migrate_legacy_keys_recursive(parsed), separators=(",", ":")
                )
            except Exception:
                out["targets_json"] = sv
        else:
            out[str(k)] = sv
    # Additive per_expert_bpw extension stays on utq.v1 (min_reader_version=1); normalize legacy v2 drafts.
    try:
        rf = json.loads(out.get("required_features_json", "[]"))
    except Exception:
        rf = []
    if isinstance(rf, list) and "per_expert_bpw" in rf and out.get("min_reader_version") == "2":
        out["min_reader_version"] = "1"
    return out


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(UTQ_STREAM_CHUNK)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _assert_no_symlink_in_path(raw_path: pathlib.Path, label: str) -> None:
    """Reject `raw_path` itself or any symlink ancestor component BEFORE resolving."""
    p = raw_path.expanduser()
    if p.is_symlink():
        raise ValueError(f"{label} must not be a symlink: {raw_path}")
    parts = p.parts
    if p.is_absolute():
        cur = pathlib.Path(parts[0])
        rest = parts[1:]
    else:
        cwd = pathlib.Path(os.getcwd())
        for anc in reversed((cwd, *cwd.parents)):
            if anc.is_symlink() and not (
                sys.platform == "darwin" and str(anc) in _DARWIN_OS_ROOT_ALIASES
            ):
                raise ValueError(f"{label} ancestor must not be a symlink: {anc}")
        cur = cwd
        rest = parts
    for part in rest:
        if part == ".":
            continue
        if part == "..":
            cur = cur.parent
            continue
        cur = cur / part
        if cur.is_symlink():
            if sys.platform == "darwin" and str(cur) in _DARWIN_OS_ROOT_ALIASES:
                continue
            raise ValueError(f"{label} path or ancestor must not be a symlink: {cur}")


def _paths_overlap(dir_a: pathlib.Path, dir_b: pathlib.Path) -> bool:
    """Return True if `dir_a` and `dir_b` overlap lexically or by filesystem identity (e.g. APFS case folding)."""
    na = pathlib.Path(os.path.normcase(os.path.normpath(str(dir_a))))
    nb = pathlib.Path(os.path.normcase(os.path.normpath(str(dir_b))))
    if na == nb or na.is_relative_to(nb) or nb.is_relative_to(na):
        return True
    if dir_a.exists():
        for cand_b in (dir_b, *dir_b.parents):
            if cand_b.exists():
                try:
                    if os.path.samefile(dir_a, cand_b):
                        return True
                except OSError:
                    pass
    if dir_b.exists():
        for cand_a in (dir_a, *dir_a.parents):
            if cand_a.exists():
                try:
                    if os.path.samefile(cand_a, dir_b):
                        return True
                except OSError:
                    pass
    return False


def _assert_no_overlap(dir_a: pathlib.Path, dir_b: pathlib.Path, label_a: str, label_b: str) -> None:
    if _paths_overlap(dir_a, dir_b):
        raise ValueError(f"{label_a} ({dir_a}) must not equal or overlap {label_b} ({dir_b})")


def _assert_contained_source(root: pathlib.Path, path: pathlib.Path) -> pathlib.Path:
    """Reject any symlink under `root` unconditionally and ensure `path` resolves inside `root`."""
    if path.is_symlink():
        raise ValueError(f"Refusing symlink inside source checkpoint: {path}")
    try:
        rel = path.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Refusing source path outside checkpoint root {root}: {path}") from exc
    cur = root
    for part in rel.parts:
        cur = cur / part
        if cur.is_symlink():
            raise ValueError(f"Refusing symlink inside source checkpoint: {cur}")
    try:
        resolved = path.resolve(strict=True)
    except OSError as exc:
        raise ValueError(f"Unresolvable or dangling source path under {root}: {path}") from exc
    if not resolved.is_relative_to(root):
        raise ValueError(f"Refusing source path escaping checkpoint root {root}: {path} -> {resolved}")
    return resolved


def _copy_file_streaming(src: pathlib.Path, dst: pathlib.Path) -> tuple[int, str]:
    dst.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    total = 0
    with open(src, "rb") as rf, open(dst, "wb") as wf:
        while True:
            buf = rf.read(UTQ_STREAM_CHUNK)
            if not buf:
                break
            wf.write(buf)
            h.update(buf)
            total += len(buf)
    return total, h.hexdigest()


def _copy_tree_contained(root: pathlib.Path, src_sub: pathlib.Path, dst_sub: pathlib.Path) -> None:
    """Recursively copy `src_sub` -> `dst_sub` while rejecting any symlink under `root` unconditionally."""
    _assert_contained_source(root, src_sub)
    dst_sub.mkdir(parents=True, exist_ok=True)
    for cur_root, dirnames, filenames in os.walk(src_sub, followlinks=False):
        cur_p = pathlib.Path(cur_root)
        _assert_contained_source(root, cur_p)
        rel = cur_p.relative_to(src_sub)
        dst_cur = dst_sub / rel
        dst_cur.mkdir(parents=True, exist_ok=True)
        for dname in sorted(dirnames):
            d_entry = cur_p / dname
            if d_entry.is_symlink():
                raise ValueError(f"Refusing symlink inside source checkpoint: {d_entry}")
            _assert_contained_source(root, d_entry)
        for fname in sorted(filenames):
            f_entry = cur_p / fname
            if f_entry.is_symlink():
                raise ValueError(f"Refusing symlink inside source checkpoint: {f_entry}")
            resolved_f = _assert_contained_source(root, f_entry)
            if not resolved_f.is_file():
                raise ValueError(f"Refusing non-regular file under {root}: {f_entry}")
            _copy_file_streaming(resolved_f, dst_cur / fname)


def _repack_utq_shard(
    src_path: pathlib.Path,
    dst_path: pathlib.Path,
    align: int = UTQ_ALIGN,
) -> tuple[int, str, int, list[str], dict[str, Any]]:
    """Stream-repack a single UTQ `.safetensors` shard with renamed tensor/metadata headers."""
    hdr, data_start, _ = read_safetensors_header(src_path)
    meta = hdr.get("__metadata__", {})
    new_meta = _remap_shard_metadata(meta if isinstance(meta, dict) else {})

    specs: list[TensorWriteSpec] = []
    u8_specs: list[TensorWriteSpec] = []
    new_names: list[str] = []
    for tname, info in hdr.items():
        if tname == "__metadata__":
            continue
        new_name = _rename_tensor_key(tname)
        new_names.append(new_name)
        dt = str(info["dtype"])
        sh = [int(d) for d in info["shape"]]
        start, end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        nbytes = end - start
        abs_start = data_start + start

        def _make_streamer(src_f: pathlib.Path, offset: int, length: int):
            def _write_fn(dst_f: Any) -> int:
                rem = length
                written = 0
                with open(src_f, "rb") as rf:
                    rf.seek(offset)
                    while rem > 0:
                        chunk = rf.read(min(UTQ_STREAM_CHUNK, rem))
                        if not chunk:
                            raise ValueError(
                                f"Unexpected EOF while streaming {src_f} at offset {offset + written}"
                            )
                        dst_f.write(chunk)
                        written += len(chunk)
                        rem -= len(chunk)
                return written

            return _write_fn

        tspec = TensorWriteSpec(new_name, dt, sh, _make_streamer(src_path, abs_start, nbytes))
        if dt == "U8":
            u8_specs.append(tspec)
        else:
            specs.append(tspec)

    specs.extend(u8_specs)
    write_aligned_safetensors_streaming(dst_path, specs, metadata=new_meta, align=align)
    new_hdr, new_data_start, new_size = read_safetensors_header(dst_path)
    return new_size, _sha256_file(dst_path), new_data_start, new_names, new_hdr


def _resolve_layer_shard_name(
    layer_key: str,
    linfo: dict[str, Any],
    shard_sizes: dict[str, int],
    config_layers: dict[str, Any] | None = None,
) -> str | None:
    cand = linfo.get("shard")
    if isinstance(cand, str) and cand in shard_sizes:
        return cand
    if isinstance(config_layers, dict):
        cl = config_layers.get(layer_key)
        if isinstance(cl, dict):
            cc = cl.get("shard")
            if isinstance(cc, str) and cc in shard_sizes:
                return cc
    candidates: list[str] = [f"model-utq-{layer_key}.safetensors"]
    if layer_key.isdigit():
        candidates.insert(0, f"model-utq-L{int(layer_key):03d}.safetensors")
    for name in candidates:
        if name in shard_sizes:
            return name
    return None


def _refresh_top_level_data_start(
    doc: dict[str, Any],
    *,
    shard_data_starts: dict[str, int],
    passthrough_shards: set[str],
) -> None:
    if "data_start" not in doc:
        return
    top_shard = doc.get("shard")
    if isinstance(top_shard, str) and top_shard in shard_data_starts:
        doc["data_start"] = shard_data_starts[top_shard]
        return
    utq_ds = [shard_data_starts[s] for s in sorted(shard_data_starts) if s not in passthrough_shards]
    if utq_ds:
        doc["data_start"] = utq_ds[0] if len(set(utq_ds)) == 1 else max(utq_ds)


def _migrate_layer_record(
    linfo: dict[str, Any],
    *,
    layer_key: str,
    shard_sizes: dict[str, int],
    shard_shas: dict[str, str],
    shard_data_starts: dict[str, int],
    config_layers: dict[str, Any] | None = None,
) -> dict[str, Any]:
    migrated = _migrate_legacy_keys_recursive(linfo)
    if not isinstance(migrated, dict):
        return linfo
    sname = _resolve_layer_shard_name(layer_key, migrated, shard_sizes, config_layers=config_layers)
    if sname is not None and sname in shard_shas:
        migrated["sha256"] = shard_shas[sname]
        migrated["file_bytes"] = shard_sizes[sname]
        if sname in shard_data_starts:
            migrated["data_start"] = shard_data_starts[sname]
    return migrated


def _migrate_utq_config(
    old_cfg: dict[str, Any],
    *,
    shard_sizes: dict[str, int],
    shard_shas: dict[str, str],
    shard_data_starts: dict[str, int],
    passthrough_shards: list[str],
    stage_dir: pathlib.Path,
    compat_fingerprint: str | None,
) -> dict[str, Any]:
    """Translate `utq_config.json` to canonical wire keys and updated shard hashes/sizes/data_start."""
    cfg = _migrate_legacy_keys_recursive(json.loads(json.dumps(old_cfg)))
    if not isinstance(cfg, dict):
        raise ValueError("Invalid utq_config.json structure")

    if isinstance(cfg.get("layers"), dict):
        cfg["layers"] = {
            str(lk): (
                _migrate_layer_record(
                    linfo,
                    layer_key=str(lk),
                    shard_sizes=shard_sizes,
                    shard_shas=shard_shas,
                    shard_data_starts=shard_data_starts,
                )
                if isinstance(linfo, dict)
                else linfo
            )
            for lk, linfo in cfg["layers"].items()
        }

    _refresh_top_level_data_start(
        cfg, shard_data_starts=shard_data_starts, passthrough_shards=set(passthrough_shards)
    )

    cfg["shard_sha256"] = dict(sorted(shard_shas.items()))
    if isinstance(cfg.get("required_features"), list) and "per_expert_bpw" in cfg["required_features"]:
        if cfg.get("min_reader_version") == 2:
            cfg["min_reader_version"] = 1
    if compat_fingerprint is not None:
        cfg["compat_fingerprint"] = compat_fingerprint
    else:
        cfg.pop("compat_fingerprint", None)

    # Recompute content-bound base_manifest_sha256 only if passthrough shards changed hash
    if cfg.get("packaging_mode") == "complete" and passthrough_shards:
        old_shas = old_cfg.get("shard_sha256") if isinstance(old_cfg.get("shard_sha256"), dict) else {}
        pt_unchanged = all(old_shas.get(s) == shard_shas.get(s) for s in passthrough_shards)
        if not pt_unchanged or not isinstance(cfg.get("base_manifest_sha256"), str):
            cfg_p = stage_dir / "config.json"
            cfg_bytes = cfg_p.read_bytes() if cfg_p.is_file() else b""
            hdr_digest = hashlib.sha256(b"config.json\x00" + cfg_bytes).hexdigest()
            cfg["base_manifest_sha256"] = complete_base_manifest_sha256(
                hdr_digest, {s: shard_shas[s] for s in passthrough_shards}
            )
    return cfg


def _validate_source_before_staging(sdir: pathlib.Path) -> dict[str, Any]:
    """Validate source `utq_config.json` and verify every recorded `shard_sha256` before writing anything."""
    old_cfg_path = sdir / "utq_config.json"
    if not old_cfg_path.exists() and not old_cfg_path.is_symlink():
        raise FileNotFoundError(f"Missing utq_config.json in {sdir}")
    resolved_cfg = _assert_contained_source(sdir, old_cfg_path)
    if not resolved_cfg.is_file():
        raise FileNotFoundError(f"Missing utq_config.json in {sdir}")
    old_cfg = json.loads(resolved_cfg.read_text(encoding="utf-8"))
    if not isinstance(old_cfg, dict):
        raise ValueError(f"Invalid utq_config.json in {sdir}")

    old_idx_path = sdir / "model.safetensors.index.json"
    if old_idx_path.exists() or old_idx_path.is_symlink():
        resolved_idx = _assert_contained_source(sdir, old_idx_path)
        parsed_idx = json.loads(resolved_idx.read_text(encoding="utf-8"))
        if not isinstance(parsed_idx, dict):
            raise ValueError(f"Invalid model.safetensors.index.json in {sdir}")

    if "shard_sha256" in old_cfg:
        raw_shas = old_cfg["shard_sha256"]
        if not isinstance(raw_shas, dict):
            raise ValueError(f"Invalid shard_sha256 map in {sdir / 'utq_config.json'}")
        for sname, expected in sorted(raw_shas.items()):
            if not isinstance(sname, str) or not sname or "/" in sname or "\\" in sname or sname in (".", ".."):
                raise ValueError(f"Unsafe shard name in source shard_sha256: {sname!r}")
            if not isinstance(expected, str) or not _HEX64_RE.fullmatch(expected):
                raise ValueError(
                    f"Invalid 64-hex SHA-256 digest in source shard_sha256[{sname!r}]: {expected!r}"
                )
            sp = sdir / sname
            if not sp.exists() and not sp.is_symlink():
                raise FileNotFoundError(f"Source shard listed in shard_sha256 is missing: {sp}")
            resolved_sp = _assert_contained_source(sdir, sp)
            if not resolved_sp.is_file():
                raise ValueError(f"Source shard is not a regular file: {sp}")
            actual = _sha256_file(resolved_sp)
            if actual != expected.lower():
                raise ValueError(
                    f"Source shard {sname} failed pre-repack SHA-256 check: "
                    f"expected {expected!r}, got {actual!r}"
                )
    return old_cfg


def repack_wire_names(
    src_dir: str | pathlib.Path,
    out_dir: str | pathlib.Path,
    *,
    base_dir: str | pathlib.Path | None = None,
    strict_align: bool = True,
    allow_empty_passthrough: bool = False,
) -> dict[str, Any]:
    """Header-repack a legacy `utq.v1` checkpoint directory into `out_dir` transactionally and verify strictly."""
    raw_src = pathlib.Path(src_dir).expanduser()
    raw_out = pathlib.Path(out_dir).expanduser()

    # Reject symlinks on src, out, base, and any of their ancestors BEFORE resolving.
    _assert_no_symlink_in_path(raw_src, "Source directory")
    _assert_no_symlink_in_path(raw_out, "Output directory")
    raw_base: pathlib.Path | None = None
    if base_dir is not None:
        raw_base = pathlib.Path(base_dir).expanduser()
        _assert_no_symlink_in_path(raw_base, "Base directory")

    if not raw_src.exists() or not raw_src.is_dir():
        raise FileNotFoundError(f"Source UTQ checkpoint directory does not exist: {raw_src}")
    sdir = raw_src.resolve(strict=True)
    odir_parent = raw_out.parent.resolve()
    odir = odir_parent / raw_out.name

    _assert_no_overlap(sdir, odir, "Source directory", "Output directory")
    for sub_name in ("base_non_experts", "base_weights"):
        cand_base = sdir / sub_name
        if cand_base.exists() or cand_base.is_symlink():
            resolved_sub = _assert_contained_source(sdir, cand_base)
            _assert_no_overlap(resolved_sub, odir, f"Source {sub_name}", "Output directory")
    if raw_base is not None:
        bdir = raw_base.resolve(strict=True) if raw_base.exists() else (raw_base.parent.resolve() / raw_base.name)
        _assert_no_overlap(sdir, bdir, "Source directory", "Base directory")
        _assert_no_overlap(bdir, odir, "Base directory", "Output directory")

    if odir.exists():
        if not odir.is_dir():
            raise FileExistsError(f"Output path exists and is not a directory: {odir}")
        if any(odir.iterdir()):
            raise FileExistsError(f"Output directory already exists and is non-empty: {odir}")

    # Validate source manifest + existing shard SHA-256 digests BEFORE creating any temp/output files.
    old_cfg = _validate_source_before_staging(sdir)

    odir_parent.mkdir(parents=True, exist_ok=True)
    stage_dir = pathlib.Path(tempfile.mkdtemp(prefix=f".{odir.name}.repack-", dir=str(odir_parent)))
    published = False
    try:
        passthrough_set = {str(s) for s in (old_cfg.get("passthrough_shards") or [])}
        shard_sizes: dict[str, int] = {}
        shard_shas: dict[str, str] = {}
        shard_data_starts: dict[str, int] = {}
        utq_shard_headers: list[tuple[str, dict[str, Any]]] = []
        weight_map: dict[str, str] = {}
        repacked_utq = 0
        copied_pt = 0
        migrated_base_dir = False
        has_per_expert = False

        for entry in sorted(sdir.iterdir()):
            name = entry.name
            resolved_entry = _assert_contained_source(sdir, entry)
            if entry.is_dir() or resolved_entry.is_dir():
                if name in ("base_non_experts", "base_weights"):
                    dst_sub = stage_dir / "base_weights"
                    _copy_tree_contained(sdir, entry, dst_sub)
                    if name == "base_non_experts":
                        migrated_base_dir = True
                else:
                    _copy_tree_contained(sdir, entry, stage_dir / name)
                continue

            if not resolved_entry.is_file():
                raise ValueError(f"Refusing non-regular file in source checkpoint: {entry}")

            if name in ("utq_config.json", "model.safetensors.index.json", "utq_quant_summary.json"):
                continue

            if name.endswith(".safetensors"):
                hdr, pt_data_start, _ = read_safetensors_header(resolved_entry)
                meta = hdr.get("__metadata__", {}) if isinstance(hdr.get("__metadata__"), dict) else {}
                has_trellis = any(
                    k != "__metadata__" and (k.endswith(".trellis") or k.endswith(".trellis_flat")) for k in hdr
                )
                is_pt = (name in passthrough_set) or (meta.get("utq_role") == "passthrough") or not has_trellis
                if is_pt:
                    sz, dig = _copy_file_streaming(resolved_entry, stage_dir / name)
                    shard_sizes[name] = sz
                    shard_shas[name] = dig
                    shard_data_starts[name] = pt_data_start
                    for k in hdr:
                        if k != "__metadata__":
                            weight_map[k] = name
                    copied_pt += 1
                else:
                    sz, dig, new_ds, new_names, new_hdr = _repack_utq_shard(
                        resolved_entry, stage_dir / name, align=UTQ_ALIGN
                    )
                    if any(tn.endswith(".trellis_flat") for tn in new_names):
                        has_per_expert = True
                    shard_sizes[name] = sz
                    shard_shas[name] = dig
                    shard_data_starts[name] = new_ds
                    utq_shard_headers.append((name, new_hdr))
                    for tn in new_names:
                        weight_map[tn] = name
                    repacked_utq += 1
            else:
                if name == "config.json":
                    try:
                        mcfg = json.loads(resolved_entry.read_text(encoding="utf-8"))
                    except Exception:
                        mcfg = None
                    if isinstance(mcfg, dict) and isinstance(mcfg.get("quantization_config"), dict):
                        new_qcfg = _migrate_legacy_keys_recursive(mcfg["quantization_config"])
                        if new_qcfg != mcfg["quantization_config"]:
                            mcfg["quantization_config"] = new_qcfg
                            write_json_atomic(stage_dir / name, mcfg)
                            continue
                _copy_file_streaming(resolved_entry, stage_dir / name)

        # Rewrite model.safetensors.index.json with rebuilt total_size
        old_idx_path = sdir / "model.safetensors.index.json"
        if old_idx_path.exists() or old_idx_path.is_symlink():
            old_idx = json.loads(_assert_contained_source(sdir, old_idx_path).read_text(encoding="utf-8"))
            idx_meta = dict(old_idx.get("metadata") or {})
        else:
            idx_meta = {
                "packaging_mode": old_cfg.get("packaging_mode", "overlay"),
                "utq_quantized_shards_only": old_cfg.get("packaging_mode") != "complete",
            }
        idx_meta["total_size"] = sum(shard_sizes.values())
        write_json_atomic(
            stage_dir / "model.safetensors.index.json",
            {"metadata": idx_meta, "weight_map": dict(sorted(weight_map.items()))},
        )

        # Compute canonical compat_fingerprint across emitted MoE shards (if any)
        compat_fp = compute_model_compat_fingerprint(utq_shard_headers)
        active_passthrough = sorted(passthrough_set & set(shard_shas))

        # Rewrite utq_config.json
        new_cfg = _migrate_utq_config(
            old_cfg,
            shard_sizes=shard_sizes,
            shard_shas=shard_shas,
            shard_data_starts=shard_data_starts,
            passthrough_shards=active_passthrough,
            stage_dir=stage_dir,
            compat_fingerprint=compat_fp,
        )
        write_json_atomic(stage_dir / "utq_config.json", new_cfg)

        # Rebuild utq_quant_summary.json if present
        old_sum_path = sdir / "utq_quant_summary.json"
        if old_sum_path.exists() or old_sum_path.is_symlink():
            resolved_sum = _assert_contained_source(sdir, old_sum_path)
            old_sum = json.loads(resolved_sum.read_text(encoding="utf-8"))
            if isinstance(old_sum, dict):
                new_sum = _migrate_legacy_keys_recursive(old_sum)
                if isinstance(new_sum, dict):
                    new_sum["out_dir"] = odir.name
                    new_sum["n_shards"] = repacked_utq + copied_pt
                    new_sum["n_utq_shards"] = repacked_utq
                    new_sum["n_passthrough_shards"] = copied_pt
                    new_sum["n_tensors"] = len(new_cfg.get("tensors") or {})
                    new_sum["total_bytes"] = sum(shard_sizes.values())
                    cfg_layers = new_cfg.get("layers") if isinstance(new_cfg.get("layers"), dict) else None
                    if isinstance(new_sum.get("layers"), dict):
                        new_sum["layers"] = {
                            str(lk): (
                                _migrate_layer_record(
                                    lv,
                                    layer_key=str(lk),
                                    shard_sizes=shard_sizes,
                                    shard_shas=shard_shas,
                                    shard_data_starts=shard_data_starts,
                                    config_layers=cfg_layers,
                                )
                                if isinstance(lv, dict)
                                else lv
                            )
                            for lk, lv in new_sum["layers"].items()
                        }
                    _refresh_top_level_data_start(
                        new_sum,
                        shard_data_starts=shard_data_starts,
                        passthrough_shards=set(active_passthrough),
                    )
                    write_json_atomic(stage_dir / "utq_quant_summary.json", new_sum)

        # Strictly verify staged output BEFORE publishing to destination
        ver = verify_utq_dir(
            stage_dir,
            strict_utq=True,
            strict_align=strict_align,
            verify_hashes=True,
            allow_empty_passthrough=allow_empty_passthrough,
        )

        # Transactional rollback-safe publish: move any pre-existing empty odir aside before rename.
        _assert_no_symlink_in_path(raw_out, "Output directory")
        backup_dir: pathlib.Path | None = None
        if odir.exists():
            if not odir.is_dir() or any(odir.iterdir()):
                raise FileExistsError(f"Output directory is non-empty before publish: {odir}")
            backup_dir = pathlib.Path(
                tempfile.mkdtemp(prefix=f".{odir.name}.old.", dir=str(odir.parent))
            )
            backup_dir.rmdir()
            os.rename(odir, backup_dir)
        try:
            os.rename(stage_dir, odir)
        except Exception:
            if backup_dir is not None and backup_dir.exists() and not odir.exists():
                try:
                    os.rename(backup_dir, odir)
                except OSError:
                    pass
            raise
        published = True
        if backup_dir is not None:
            shutil.rmtree(backup_dir, ignore_errors=True)
    finally:
        if not published:
            shutil.rmtree(stage_dir, ignore_errors=True)

    return {
        "ok": True,
        "src_dir": str(sdir),
        "out_dir": str(odir),
        "input_dir": str(sdir),
        "output_dir": str(odir),
        "repacked_utq_shards": repacked_utq,
        "copied_passthrough_shards": copied_pt,
        "migrated_base_non_experts": migrated_base_dir,
        "has_per_expert": has_per_expert,
        "verified": ver,
    }


def repack_utq_checkpoint(
    input_dir: str | pathlib.Path,
    output_dir: str | pathlib.Path,
    *,
    base_dir: str | pathlib.Path | None = None,
    overwrite: bool = False,
    verify: bool = True,
    strict_align: bool = True,
    allow_empty_passthrough: bool = False,
) -> dict[str, Any]:
    """Compatibility entry point for `repack_wire_names` supporting `per_expert_bpw` checkpoints."""
    _ = verify
    if overwrite:
        raw_out = pathlib.Path(output_dir).expanduser()
        _assert_no_symlink_in_path(raw_out, "Output directory")
        if raw_out.exists() and raw_out.is_dir():
            shutil.rmtree(raw_out)
    return repack_wire_names(
        input_dir,
        output_dir,
        base_dir=base_dir,
        strict_align=strict_align,
        allow_empty_passthrough=allow_empty_passthrough,
    )


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Header-repack a legacy utq.v1 checkpoint directory to canonical wire names (zero re-quantization).",
        allow_abbrev=False,
    )
    ap.add_argument("src_dir", help="Path to existing legacy utq.v1 checkpoint directory.")
    ap.add_argument(
        "-o",
        "--output",
        dest="out_dir",
        required=True,
        help="Destination directory for repacked checkpoint.",
    )
    ap.add_argument(
        "--allow-empty-passthrough",
        action="store_true",
        help="Allow complete-mode checkpoints without passthrough shards (synthetic all-quantized models).",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    res = repack_wire_names(
        args.src_dir,
        args.out_dir,
        strict_align=True,
        allow_empty_passthrough=bool(args.allow_empty_passthrough),
    )
    print(
        f"[utq-repack] PASS -> {res['out_dir']} "
        f"(utq_shards={res['repacked_utq_shards']}, passthrough={res['copied_passthrough_shards']}, "
        f"verified_tensors={res['verified']['n_tensors']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
