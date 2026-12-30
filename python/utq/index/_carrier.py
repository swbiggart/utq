# SPDX-License-Identifier: Apache-2.0
"""Dense-carrier shard extraction and finalized SHA verification helpers for `utq mix`."""
from __future__ import annotations

import json
import os
import pathlib
import tempfile
from typing import Any

from .._core.compat import check_sources_compatible, is_moe_shard_header, shard_compat_fingerprint_from_header
from .._core.paths import (
    assert_safe_output_file,
    read_safetensors_header,
    require_safe_rel_path,
    same_dir_path,
)
from ..pack import TensorWriteSpec, validate_safe_shard_filename
from ._helpers import _actual_disk_name, _sha256_file

_MIX_STATE_FILE = "utq_mix_state.json"


def _load_mix_state(odir: pathlib.Path) -> dict[str, dict[str, dict[str, Any]]]:
    sp = odir / _MIX_STATE_FILE
    if not sp.is_file():
        return {}
    try:
        raw = json.loads(sp.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


def _local_source_live_sha(source: dict[str, Any], lkey: str) -> str | None:
    if str(source.get("source_kind")) != "local":
        return None
    fn = validate_safe_shard_filename(source["shards"][lkey]["filename"], f"local_source:L{lkey}")
    p = require_safe_rel_path(pathlib.Path(source["local_dir"]).expanduser().resolve(), fn, "source_shard")
    return _sha256_file(p)


def _check_carrier_compatibility(carrier: dict, donor: dict, path: str, layer: str) -> None:
    from ..pack.constants import encoder_tags_equivalent

    cm = dict(carrier.get("__metadata__") or {})
    dm = dict(donor.get("__metadata__") or {})
    label = f"moe_donor:L{layer}"
    split = cm.get("scope") == "dense" and dm.get("scope") == "experts"
    if split:
        if is_moe_shard_header(carrier) or not is_moe_shard_header(donor):
            raise ValueError(f"{path}: incompatible dense/expert geometry")
        if not any(k.endswith(".trellis") and len(v["shape"]) == 3 for k, v in carrier.items()):
            raise ValueError(f"{path}: no dense projections")
        for header in (carrier, donor):
            for key, tensor in header.items():
                suffix = key.rsplit(".", 1)[-1]
                expected = {"trellis": "U32", "trellis_flat": "U32", "scales": "F32", "signs": "U32"}.get(suffix)
                if expected and tensor.get("dtype") != expected:
                    raise ValueError(f"{path}: incompatible tensor dtype for {key}, expected {expected}")
        # Their projection sets are disjoint. Compare only the common model
        # identity through the same fingerprint function, then check layer provenance.
        carrier, donor = {"__metadata__": cm}, {"__metadata__": dm}
    c_fp = shard_compat_fingerprint_from_header(carrier, ctx=path)
    r_fp = shard_compat_fingerprint_from_header(donor, ctx=label)
    if c_fp != r_fp:
        raise ValueError(f"Dense carrier {path} compat_fingerprint={c_fp!r} disagrees with MoE donor {r_fp!r}")
    if cm.get("scope") in ("all", "dense") and dm.get("scope") == "experts":
        dm["scope"] = cm["scope"]
    check_sources_compatible([(path, cm), (label, dm)], require_weight_fp=split)
    for key in ("format", "format_version", "mul_const", "bit_order", "dtype", "weight_dtype",
                "signs_dtype", "layout", "trellis_layout", "tile_shape", "scale_factor", "hadamard_block",
                "rot_out", "tail_bite", "source_dtype", "torch_dtype", "utq_layout", "utq_abi_version"):
        c_val, d_val = cm.get(key), dm.get(key)
        if key == "scale_factor":
            c_val = "128.0" if c_val is None else c_val
            d_val = "128.0" if d_val is None else d_val
        if c_val != d_val:
            raise ValueError(f"{path}: incompatible {key} for {label}")
    if split and not encoder_tags_equivalent([cm.get("encoder_tag"), dm.get("encoder_tag")]):
        raise ValueError(f"{path}: incompatible encoder_tag for {label}")


def _append_dense_carrier_layer(
    dense_carrier_dir: pathlib.Path,
    shard_name: str,
    lkey: str,
    *,
    specs: list[TensorWriteSpec],
    rate_map_out: dict[str, int],
    cb_map_out: dict[str, int],
    su_alias_out: dict[str, str],
    orig_shapes_extra: dict[str, Any],
    written_su_keys: set[str],
    local_source_shas: dict[str, str],
    ref_hdr: dict[str, Any] | None = None,
    expected_carrier_sha: str | None = None,
) -> None:
    """Append colocated 3D dense UTQ projections from `dense_carrier_dir/shard_name`."""
    c_path = require_safe_rel_path(dense_carrier_dir, shard_name, f"dense_carrier:L{lkey}")
    if not c_path.is_file():
        raise FileNotFoundError(f"dense_carrier_dir missing layer shard: {c_path}")
    live_c_sha = _sha256_file(c_path)
    if expected_carrier_sha is not None and live_c_sha != str(expected_carrier_sha).strip().lower():
        raise ValueError(
            f"Dense carrier {c_path} SHA-256 mismatch: live={live_c_sha[:16]} != planned={str(expected_carrier_sha)[:16]}"
        )
    local_source_shas["__dense_carrier__"] = live_c_sha
    c_hdr, c_dstart, _ = read_safetensors_header(c_path)
    c_meta = dict(c_hdr.get("__metadata__", {}) or {})
    if ref_hdr is not None:
        _check_carrier_compatibility(c_hdr, ref_hdr, str(c_path), lkey)
    c_cb_map = json.loads(c_meta.get("codebook_map_json", "{}"))
    c_rate_map = json.loads(c_meta.get("bpw_x2_map_json", "{}"))
    c_su_al = json.loads(c_meta.get("signs_alias_json", "{}"))
    c_osh = json.loads(c_meta.get("orig_shapes_json", "{}"))
    with c_path.open("rb") as cf:
        def _read_c(k_name: str) -> bytes:
            o0, o1 = int(c_hdr[k_name]["data_offsets"][0]), int(c_hdr[k_name]["data_offsets"][1])
            cf.seek(c_dstart + o0)
            buf = cf.read(o1 - o0)
            if len(buf) != o1 - o0:
                raise ValueError(f"Short read on carrier tensor {k_name}")
            return buf

        for k, v in sorted(c_hdr.items()):
            if k == "__metadata__" or not isinstance(v, dict) or not k.endswith(".trellis"):
                continue
            if len(v.get("shape", ())) != 3:
                continue
            dpfx = k[: -len(".trellis")]
            specs.append(TensorWriteSpec(f"{dpfx}.trellis", "U32", list(v["shape"]), _read_c(f"{dpfx}.trellis")))
            specs.append(
                TensorWriteSpec(
                    f"{dpfx}.scales", "F32", list(c_hdr[f"{dpfx}.scales"]["shape"]), _read_c(f"{dpfx}.scales")
                )
            )
            d_su_key = f"{dpfx}.signs" if f"{dpfx}.signs" in c_hdr else c_su_al.get(dpfx)
            if not d_su_key or d_su_key not in c_hdr:
                raise KeyError(f"Carrier {c_path}: missing signs for {dpfx}")
            if f"{dpfx}.signs" not in c_hdr:
                su_alias_out[dpfx] = d_su_key
            if d_su_key not in written_su_keys:
                specs.append(TensorWriteSpec(d_su_key, "U32", list(c_hdr[d_su_key]["shape"]), _read_c(d_su_key)))
                written_su_keys.add(d_su_key)
            rate_map_out[dpfx] = int(c_rate_map.get(dpfx, int(v["shape"][-1]) // 4))
            cb_map_out[dpfx] = int(c_cb_map.get(dpfx, int(c_meta.get("codebook_id", 0))))
            if dpfx in c_osh:
                orig_shapes_extra[dpfx] = c_osh[dpfx]


def _copy_aux_shard_file(
    aux_src: pathlib.Path,
    aux_name: str,
    odir: pathlib.Path,
    *,
    expected_filenames: set[str],
    expected_paths: list[pathlib.Path],
    expected_shas: dict[str, str],
    expected_size_bytes: int | None = None,
    expected_sha256: str | None = None,
) -> str:
    """Atomically copy one auxiliary safetensors shard (`embed`/`lm_head`) into `odir`, verify, and record its SHA."""
    from ..pack import verify_utq_safetensors

    if not aux_src.is_file():
        raise FileNotFoundError(f"Auxiliary donor shard does not exist: {aux_src}")
    safe_name = validate_safe_shard_filename(aux_name, "aux_shard")
    aux_dst = assert_safe_output_file(odir / safe_name, "dense_carrier_aux", root=odir)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{safe_name}.", suffix=".tmp", dir=str(odir))
    tmp_p = pathlib.Path(tmp_name)
    try:
        copied = 0
        with aux_src.open("rb") as fin, os.fdopen(fd, "wb") as fout:
            while True:
                chunk = fin.read(4 * 1024 * 1024)
                if not chunk:
                    break
                copied += len(chunk)
                fout.write(chunk)
            fout.flush()
            os.fsync(fout.fileno())
        if expected_size_bytes is not None and copied != int(expected_size_bytes):
            raise ValueError(
                f"Auxiliary donor {aux_src} size mismatch: copied={copied} != planned={int(expected_size_bytes)}"
            )
        sha = _sha256_file(tmp_p)
        if expected_sha256 is not None and sha != str(expected_sha256).lower():
            raise ValueError(
                f"Auxiliary donor {aux_src} SHA-256 mismatch: live={sha[:16]} != planned={str(expected_sha256)[:16]}"
            )
        verify_utq_safetensors(tmp_p, strict_utq=True, strict_align=False)
        os.replace(tmp_p, aux_dst)
    except Exception:
        tmp_p.unlink(missing_ok=True)
        raise
    expected_filenames.add(safe_name)
    expected_paths.append(aux_dst)
    expected_shas[safe_name] = sha
    return sha


def _copy_dense_carrier_aux_shards(
    dense_carrier_dir: pathlib.Path,
    odir: pathlib.Path,
    *,
    expected_filenames: set[str],
    expected_paths: list[pathlib.Path],
    expected_shas: dict[str, str],
) -> None:
    """Copy quantized auxiliary `lm_head`/`embed` shards from `dense_carrier_dir` into `odir`."""
    for aux_name in ("model-utq-lm_head.safetensors", "model-utq-embed.safetensors"):
        aux_src = require_safe_rel_path(dense_carrier_dir, aux_name, "dense_carrier_aux")
        if aux_src.is_file():
            _copy_aux_shard_file(
                aux_src,
                aux_name,
                odir,
                expected_filenames=expected_filenames,
                expected_paths=expected_paths,
                expected_shas=expected_shas,
            )


def _resolve_joint_carrier_plan(
    recipe: dict[str, Any],
    odir: pathlib.Path | None = None,
    *,
    allow_local: bool = True,
) -> tuple[dict[str, pathlib.Path], list[tuple[str, pathlib.Path, int | None, str | None]]]:
    """Extract per-layer dense donor dirs and pinned auxiliary (`embed`/`lm_head`) specs from `joint_plan`."""
    jp = recipe.get("joint_plan")
    if not isinstance(jp, dict):
        return {}, []
    layer_carriers: dict[str, pathlib.Path] = {}
    if jp.get("has_explicit_dense"):
        donors = jp.get("dense_donors") or {}
        for lkey, dkey in (jp.get("layer_dense_donor") or {}).items():
            dinfo = donors.get(dkey)
            if isinstance(dinfo, dict) and isinstance(dinfo.get("local_dir"), str) and dinfo["local_dir"].strip():
                if not allow_local:
                    raise ValueError(f"joint_plan references local dense donor {dinfo['local_dir']!r} with allow_local=False")
                cdir = pathlib.Path(dinfo["local_dir"]).expanduser().resolve()
                if odir is not None and same_dir_path(odir, cdir):
                    raise ValueError(f"Output directory {odir} must not equal joint dense donor {cdir}")
                layer_carriers[str(lkey)] = cdir
    aux_files: list[tuple[str, pathlib.Path, int | None, str | None]] = []
    for field, aux_name in (("embed", "model-utq-embed.safetensors"), ("lm_head", "model-utq-lm_head.safetensors")):
        ainfo = jp.get(field)
        if isinstance(ainfo, dict) and isinstance(ainfo.get("path"), str) and ainfo["path"].strip():
            if not allow_local:
                raise ValueError(f"joint_plan references local {field} donor {ainfo['path']!r} with allow_local=False")
            ap = pathlib.Path(ainfo["path"]).expanduser().resolve()
            if odir is not None and same_dir_path(odir, ap.parent):
                raise ValueError(f"Output directory {odir} must not overlap joint {field} donor dir {ap.parent}")
            exp_sz = int(ainfo["size_bytes"]) if ainfo.get("size_bytes") is not None else None
            exp_sha = str(ainfo["sha256"]).strip().lower() if isinstance(ainfo.get("sha256"), str) and ainfo["sha256"].strip() else None
            if (
                exp_sz is None or exp_sz <= 0
                or exp_sha is None or len(exp_sha) != 64 or any(c not in "0123456789abcdef" for c in exp_sha)
            ):
                raise ValueError(f"joint_plan.{field} local donor {ap} missing required sha256/size_bytes pin")
            aux_files.append((aux_name, ap, exp_sz, exp_sha))
    return layer_carriers, aux_files


def _resolve_joint_carrier_shas(recipe: dict[str, Any]) -> dict[str, str]:
    """Return pinned per-layer SHA-256 digests for local dense donors declared in `joint_plan`."""
    jp = recipe.get("joint_plan")
    if not isinstance(jp, dict) or not jp.get("has_explicit_dense"):
        return {}
    donors = jp.get("dense_donors") or {}
    out: dict[str, str] = {}
    for lkey, dkey in (jp.get("layer_dense_donor") or {}).items():
        dinfo = donors.get(dkey)
        has_local = isinstance(dinfo, dict) and isinstance(dinfo.get("local_dir"), str) and bool(dinfo["local_dir"].strip())
        lshas = dinfo.get("layer_shas") if isinstance(dinfo, dict) else None
        sha = lshas.get(str(lkey)) if isinstance(lshas, dict) else None
        sha_s = sha.strip().lower() if isinstance(sha, str) and sha.strip() else None
        if sha_s is not None and len(sha_s) == 64 and all(c in "0123456789abcdef" for c in sha_s):
            out[str(lkey)] = sha_s
        elif has_local:
            raise ValueError(
                f"joint_plan local dense donor {dkey!r} missing required layer_shas pin for layer {lkey}"
            )
    return out


def _check_pre_finalize_shards(
    odir: pathlib.Path,
    expected_filenames: set[str],
    expected_paths: list[pathlib.Path],
) -> None:
    """Reject unexpected or mixed-naming shards in `odir` before running `finalize_utq_dir`."""
    extra_disk = sorted(
        p.name
        for p in odir.glob("*.safetensors")
        if p.name not in expected_filenames and not any(same_dir_path(p, ep) for ep in expected_paths if ep.exists())
    )
    if extra_disk:
        raise ValueError(
            f"Output directory {odir} contains unexpected shard(s) not in recipe: {extra_disk}; "
            "remove them or use a clean output directory."
        )
    disk_names = {_actual_disk_name(odir, odir / fn) for fn in expected_filenames}
    has_prefixed = any(fn.startswith("model-utq-") for fn in disk_names)
    has_unprefixed = any(not fn.startswith("model-utq-") for fn in disk_names)
    if has_prefixed and has_unprefixed:
        raise ValueError(
            f"Cannot finalize mixed 'model-utq-*' and non-'model-utq-*' shard filenames in {odir}: "
            f"{sorted(disk_names)}"
        )


def _verify_finalized_mix_shas(odir: pathlib.Path, expected_shas: dict[str, str]) -> None:
    """Verify every finalized shard digest matches the assembled SHA-256."""
    cfg_written = json.loads((odir / "utq_config.json").read_text(encoding="utf-8"))
    idx_shas = cfg_written.get("shard_sha256") or {}
    if len(idx_shas) != len(expected_shas):
        raise ValueError(
            f"Finalization shard count mismatch: indexed {sorted(idx_shas)} != expected {sorted(expected_shas)}"
        )
    for fn, exp_sha in sorted(expected_shas.items()):
        ep = odir / fn
        matched_sha = next(
            (sha for k, sha in idx_shas.items() if k == fn or same_dir_path(odir / k, ep)),
            None,
        )
        if matched_sha != exp_sha:
            raise ValueError(
                f"Finalization manifest mismatch for {fn!r}: indexed sha={matched_sha!r} != assembled {exp_sha!r}"
            )


def _download_whole_layer_shard(
    source: dict[str, Any],
    lkey: str,
    dst_p: pathlib.Path,
    odir: pathlib.Path,
    *,
    compat_fp: str,
    hf_token: str | None,
    url_resolver: Any,
    api: Any,
    repo_info_cache: dict[tuple[str, str], dict[str, tuple[int, str | None]] | None],
) -> tuple[str, dict[str, Any], int, int]:
    """Download and verify one whole-layer shard with a single retry on `RemoteShardChangedError`."""
    from ._helpers import _verify_whole_layer_shard
    from ._verify import _verify_remote_shard_pin
    from .range_io import RemoteShardChangedError, _open_source_shard

    sinfo = source["shards"][lkey]
    bytes_fetched = 0
    http_requests = 0
    for _shard_try in range(2):
        src = _open_source_shard(
            source, str(sinfo["filename"]), hf_token=hf_token, url_resolver=url_resolver
        )
        fd, tmp_name = tempfile.mkstemp(prefix=f".{dst_p.name}.", suffix=".tmp", dir=str(odir))
        os.close(fd)
        tmp_p = pathlib.Path(tmp_name)
        try:
            src.stream_full_to(tmp_p, int(sinfo["size_bytes"]))
            sha_now = _sha256_file(tmp_p)
            _verify_remote_shard_pin(
                source, lkey, src, api=api, repo_info_cache=repo_info_cache,
                hf_token=hf_token, url_resolver=url_resolver, precomputed_sha=sha_now,
            )
            wmeta = _verify_whole_layer_shard(tmp_p, lkey, source, compat_fp, precomputed_sha=sha_now)
            assert_safe_output_file(dst_p, f"layers[{lkey}]", root=odir)
            os.replace(tmp_p, dst_p)
            bytes_fetched += src.bytes_fetched
            http_requests += src.http_requests
            return sha_now, wmeta, bytes_fetched, http_requests
        except RemoteShardChangedError:
            bytes_fetched += src.bytes_fetched
            http_requests += src.http_requests
            if tmp_p.exists():
                tmp_p.unlink()
            if _shard_try == 1:
                raise
        except Exception:
            if tmp_p.exists():
                tmp_p.unlink()
            raise
    raise RuntimeError(f"Exhausted retries downloading whole-layer shard for layer {lkey}")
