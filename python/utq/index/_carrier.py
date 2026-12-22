# SPDX-License-Identifier: Apache-2.0
"""Dense-carrier shard extraction and finalized SHA verification helpers for `utq mix`."""
from __future__ import annotations

import json
import os
import pathlib
import tempfile
from typing import Any

from .._core.compat import check_sources_compatible, shard_compat_fingerprint_from_header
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
) -> None:
    """Append colocated 3D dense UTQ projections from `dense_carrier_dir/shard_name`."""
    c_path = require_safe_rel_path(dense_carrier_dir, shard_name, f"dense_carrier:L{lkey}")
    if not c_path.is_file():
        raise FileNotFoundError(f"dense_carrier_dir missing layer shard: {c_path}")
    local_source_shas["__dense_carrier__"] = _sha256_file(c_path)
    c_hdr, c_dstart, _ = read_safetensors_header(c_path)
    c_meta = dict(c_hdr.get("__metadata__", {}) or {})
    if ref_hdr is not None:
        c_fp = shard_compat_fingerprint_from_header(c_hdr, ctx=str(c_path))
        r_fp = shard_compat_fingerprint_from_header(ref_hdr, ctx=f"moe_donor:L{lkey}")
        if not c_fp or not r_fp or c_fp != r_fp:
            raise ValueError(
                f"Dense carrier {c_path} compat_fingerprint={c_fp!r} disagrees with MoE donor {r_fp!r}"
            )
        r_meta = dict(ref_hdr.get("__metadata__", {}) or {})
        c_check = dict(c_meta)
        if c_check.get("scope") == "all" and r_meta.get("scope") == "experts":
            r_meta["scope"] = "all"
        check_sources_compatible([(str(c_path), c_check), (f"moe_donor:L{lkey}", r_meta)], require_weight_fp=False)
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
            aux_dst = assert_safe_output_file(odir / aux_name, "dense_carrier_aux", root=odir)
            fd, tmp_name = tempfile.mkstemp(prefix=f".{aux_name}.", suffix=".tmp", dir=str(odir))
            tmp_p = pathlib.Path(tmp_name)
            try:
                with aux_src.open("rb") as fin, os.fdopen(fd, "wb") as fout:
                    while True:
                        chunk = fin.read(4 * 1024 * 1024)
                        if not chunk:
                            break
                        fout.write(chunk)
                    fout.flush()
                    os.fsync(fout.fileno())
                os.replace(tmp_p, aux_dst)
            except Exception:
                tmp_p.unlink(missing_ok=True)
                raise
            expected_filenames.add(aux_name)
            expected_paths.append(aux_dst)
            expected_shas[aux_name] = _sha256_file(aux_dst)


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
