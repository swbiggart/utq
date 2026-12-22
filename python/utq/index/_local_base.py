# SPDX-License-Identifier: Apache-2.0
"""Fail-closed complete local UTQ checkpoint inspection and identity checks for delta mixing."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import pathlib
import re
from typing import Any

from .._core.compat import shard_compat_fingerprint_from_header
from .._core.overlay import complete_base_manifest_sha256
from .._core.paths import assert_contained_file, read_safetensors_header, require_safe_rel_path
from .._core.shard import extract_auto_map_module_files
from ..pack import (
    UTQ_COMPLETE_META_FILES,
    UTQ_FORMAT_VERSION,
    UTQ_MIN_READER_VERSION,
    validate_safe_shard_filename,
    verify_utq_dir,
)

_LAYER_SHARD_RX = re.compile(r"^(?:model-utq-)?L(\d+)\.safetensors$")
_HEX64_RX = re.compile(r"^[0-9a-f]{64}$")


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            blk = f.read(4 * 1024 * 1024)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def is_local_notice_filename(name: str) -> bool:
    """Return True iff `name` is an upstream/PLE license or notice file preserved during staging."""
    u = name.upper()
    return (
        u.startswith(
            ("LICENSE", "NOTICE", "THIRD_PARTY_NOTICES", "PLE_LICENSE", "PLE_NOTICE", "PLE_THIRD_PARTY_NOTICES")
        )
        or u in ("MODEL_LICENSE", "PLE_MODEL_LICENSE")
    )


@dataclasses.dataclass(frozen=True)
class LocalCheckpointInfo:
    """Validated inventory and cryptographic identity of a local complete `utq.v1` checkpoint."""

    root: pathlib.Path
    config_json: dict[str, Any]
    utq_config: dict[str, Any]
    compat_fingerprint: str
    base_manifest_sha256: str
    routed_layer_shards: dict[str, pathlib.Path]
    routed_layer_shas: dict[str, str]
    aux_utq_shards: tuple[str, ...]
    passthrough_shards: tuple[str, ...]
    non_layer_shas: dict[str, str]
    local_shared_bytes: int
    metadata_files: tuple[str, ...]
    notice_files: tuple[str, ...]


def _extract_model_arch_summary(cfg: dict[str, Any]) -> dict[str, Any]:
    """Extract canonical architecture fields (handling multimodal nested `text_config`)."""
    tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    has_exp = "num_experts" in tc or "num_local_experts" in tc
    num_exp = tc.get("num_experts") if "num_experts" in tc else tc.get("num_local_experts")
    return {
        "model_type": cfg.get("model_type"),
        "text_model_type": tc.get("model_type"),
        "has_num_hidden_layers": "num_hidden_layers" in tc,
        "num_hidden_layers": tc.get("num_hidden_layers"),
        "has_num_experts": has_exp,
        "num_experts": num_exp,
        "has_hidden_size": "hidden_size" in tc,
        "hidden_size": tc.get("hidden_size"),
        "has_moe_intermediate_size": "moe_intermediate_size" in tc,
        "moe_intermediate_size": tc.get("moe_intermediate_size"),
    }


def _collect_staged_metadata_and_notices(
    root: pathlib.Path,
    utq_cfg: dict[str, Any],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Collect ONLY the metadata and notice files actually staged by `_local_finalize`."""
    meta_candidates: set[str] = set(UTQ_COMPLETE_META_FILES)
    meta_candidates.update(extract_auto_map_module_files(root))
    meta_files: list[str] = []
    for name in sorted(meta_candidates):
        p = assert_contained_file(root, name, "local_checkpoint_metadata")
        if p is not None and p.is_file():
            meta_files.append(name)

    notice_set: set[str] = set()
    for p in sorted(root.iterdir()):
        if p.is_file() and not p.name.startswith(".") and is_local_notice_filename(p.name):
            if assert_contained_file(root, p.name, "local_checkpoint_notice") is not None:
                notice_set.add(p.name)
    raw_copied = utq_cfg.get("copied_notices")
    if isinstance(raw_copied, list):
        for item in raw_copied:
            if isinstance(item, str) and item and is_local_notice_filename(item):
                p = assert_contained_file(root, item, "local_checkpoint_notice")
                if p is not None and p.is_file():
                    notice_set.add(item)
    return tuple(meta_files), tuple(sorted(notice_set))


def _validate_complete_base_identity(
    local_cfg: dict[str, Any],
    non_layer_shas: dict[str, str],
    passthrough_shards: tuple[str, ...],
    expected_overlay_base_sha: str | None,
    *,
    require_base_sha: bool = True,
) -> str:
    local_base_sha = str(local_cfg.get("base_manifest_sha256") or "").lower()
    if not _HEX64_RX.match(local_base_sha):
        raise ValueError(
            f"Local checkpoint utq_config.json missing valid 64-hex base_manifest_sha256: {local_base_sha!r}"
        )
    if require_base_sha and not expected_overlay_base_sha:
        raise ValueError(
            "Target index/recipe is missing base_manifest_sha256; refusing to mix against --local-checkpoint "
            "without verifiable base model identity"
        )
    if expected_overlay_base_sha:
        ov_sha = str(expected_overlay_base_sha).lower()
        if not _HEX64_RX.match(ov_sha):
            raise ValueError(f"Index/recipe has invalid base_manifest_sha256: {expected_overlay_base_sha!r}")
        pt_shas = {name: non_layer_shas[name] for name in passthrough_shards}
        expected_complete = complete_base_manifest_sha256(ov_sha, pt_shas) if pt_shas else ov_sha
        if local_base_sha != expected_complete:
            raise ValueError(
                "Local checkpoint base_manifest_sha256 mismatch against target index/recipe "
                f"(local={local_base_sha[:16]} != expected_complete={expected_complete[:16]})"
            )
    return local_base_sha


def inspect_local_checkpoint(
    local_dir: str | pathlib.Path,
    *,
    expected_compat_fp: str | None = None,
    expected_overlay_base_sha: str | None = None,
    expected_layers: set[str] | None = None,
    verify_hashes: bool = True,
    require_base_sha: bool = True,
) -> LocalCheckpointInfo:
    """Validate a complete local `utq.v1` checkpoint and build its verified shard inventory."""
    raw = pathlib.Path(local_dir).expanduser()
    if not raw.is_dir():
        raise FileNotFoundError(f"Local checkpoint directory does not exist: {raw}")
    root = raw.resolve()

    cfg_p = assert_contained_file(root, "utq_config.json", "local_checkpoint")
    model_cfg_p = assert_contained_file(root, "config.json", "local_checkpoint")
    if cfg_p is None or not cfg_p.is_file():
        raise ValueError(f"Local checkpoint missing utq_config.json: {root}")
    if model_cfg_p is None or not model_cfg_p.is_file():
        raise ValueError(f"Local checkpoint missing config.json: {root}")

    utq_cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    model_cfg = json.loads(model_cfg_p.read_text(encoding="utf-8"))
    if not isinstance(utq_cfg, dict) or not isinstance(model_cfg, dict):
        raise ValueError(f"Local checkpoint has invalid JSON config in {root}")

    if str(utq_cfg.get("packaging_mode") or "") != "complete":
        raise ValueError(
            f"--local-checkpoint requires packaging_mode='complete', got {utq_cfg.get('packaging_mode')!r} in {root}"
        )
    fmt_ver = utq_cfg.get("format_version")
    if isinstance(fmt_ver, bool) or fmt_ver != UTQ_FORMAT_VERSION:
        raise ValueError(
            f"Unsupported local checkpoint format_version={fmt_ver!r} (expected {UTQ_FORMAT_VERSION})"
        )
    min_reader = utq_cfg.get("min_reader_version", UTQ_MIN_READER_VERSION)
    if isinstance(min_reader, bool) or not isinstance(min_reader, int) or min_reader > UTQ_MIN_READER_VERSION:
        raise ValueError(
            f"Local checkpoint requires min_reader_version={min_reader!r} > {UTQ_MIN_READER_VERSION}"
        )

    if verify_hashes:
        verify_utq_dir(root, strict_align=False, verify_hashes=True)

    decl_shas_raw = utq_cfg.get("shard_sha256")
    if not isinstance(decl_shas_raw, dict) or not decl_shas_raw:
        raise ValueError(f"Local checkpoint utq_config.json missing shard_sha256 manifest in {root}")
    decl_shas = {
        validate_safe_shard_filename(str(k), "local_shard_sha256"): str(v).lower()
        for k, v in decl_shas_raw.items()
    }

    pt_raw = utq_cfg.get("passthrough_shards") or []
    if not isinstance(pt_raw, list):
        raise ValueError(f"Local checkpoint utq_config.json has invalid passthrough_shards in {root}")
    passthrough_shards = tuple(sorted(validate_safe_shard_filename(str(s), "passthrough_shards") for s in pt_raw))
    pt_set = set(passthrough_shards)

    routed_layer_shards: dict[str, pathlib.Path] = {}
    routed_layer_shas: dict[str, str] = {}
    aux_utq_shards: list[str] = []
    non_layer_shas: dict[str, str] = {}
    compat_fp_seen: str | None = None
    shared_bytes = 0

    for sname in sorted(decl_shas):
        sp = require_safe_rel_path(root, sname, "local_checkpoint_shard")
        if not sp.is_file():
            raise FileNotFoundError(f"Local checkpoint missing declared shard: {sp}")
        live_sha = decl_shas[sname] if verify_hashes else _sha256_file(sp)
        if not _HEX64_RX.match(live_sha):
            raise ValueError(f"Local checkpoint shard {sname!r} has invalid SHA-256 {live_sha!r}")
        if not verify_hashes and live_sha != decl_shas[sname]:
            raise ValueError(
                f"Local checkpoint shard {sname!r} SHA-256 mismatch ({live_sha[:16]} != {decl_shas[sname][:16]})"
            )

        if sname in pt_set:
            non_layer_shas[sname] = live_sha
            shared_bytes += sp.stat().st_size
            continue

        hdr, _, _ = read_safetensors_header(sp)
        m_lay = _LAYER_SHARD_RX.match(sname)
        has_4d_or_flat = any(
            k != "__metadata__"
            and isinstance(v, dict)
            and (
                (k.endswith(".trellis") and len(v.get("shape") or ()) == 4)
                or k.endswith(".trellis_flat")
            )
            for k, v in hdr.items()
        )
        if m_lay and has_4d_or_flat:
            lkey = str(int(m_lay.group(1)))
            if lkey in routed_layer_shards:
                raise ValueError(f"Local checkpoint has duplicate layer shard for layer {lkey}")
            sfp = shard_compat_fingerprint_from_header(hdr, ctx=str(sp))
            if not sfp:
                raise ValueError(f"Local checkpoint shard {sp} missing valid compat_fingerprint")
            if compat_fp_seen is None:
                compat_fp_seen = sfp
            elif sfp != compat_fp_seen:
                raise ValueError(
                    f"Local checkpoint layer {lkey} compat_fingerprint={sfp} != prior {compat_fp_seen}"
                )
            routed_layer_shards[lkey] = sp
            routed_layer_shas[lkey] = live_sha
        else:
            aux_utq_shards.append(sname)
            non_layer_shas[sname] = live_sha
            shared_bytes += sp.stat().st_size

    if not routed_layer_shards or compat_fp_seen is None:
        raise ValueError(f"Local checkpoint contains no routed UTQ MoE layer shards: {root}")

    if expected_compat_fp is not None and compat_fp_seen != str(expected_compat_fp):
        raise ValueError(
            f"Local checkpoint compat_fingerprint={compat_fp_seen!r} != target {expected_compat_fp!r}"
        )
    if expected_layers is not None and set(routed_layer_shards.keys()) != set(expected_layers):
        raise ValueError(
            f"Local checkpoint layer set {sorted(routed_layer_shards)} != target {sorted(expected_layers)}"
        )

    base_sha = _validate_complete_base_identity(
        utq_cfg, non_layer_shas, passthrough_shards, expected_overlay_base_sha,
        require_base_sha=require_base_sha,
    )

    meta_files, notice_files = _collect_staged_metadata_and_notices(root, utq_cfg)
    for sf in sorted(set(meta_files) | set(notice_files)):
        shared_bytes += (root / sf).stat().st_size

    return LocalCheckpointInfo(
        root=root,
        config_json=model_cfg,
        utq_config=utq_cfg,
        compat_fingerprint=compat_fp_seen,
        base_manifest_sha256=base_sha,
        routed_layer_shards=routed_layer_shards,
        routed_layer_shas=routed_layer_shas,
        aux_utq_shards=tuple(sorted(aux_utq_shards)),
        passthrough_shards=passthrough_shards,
        non_layer_shas=non_layer_shas,
        local_shared_bytes=shared_bytes,
        metadata_files=meta_files,
        notice_files=notice_files,
    )


def _require_pos_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
        raise ValueError(f"Local config.json has invalid {name}={val!r} (expected positive integer)")
    return int(val)


def _dim_matches_padded(cfg_dim: int, padded_dim: int, orig_dim: int | None, _pad_align: int) -> bool:
    """Require exact match against `orig_dim` when padded, or exact match against `padded_dim` when unpadded."""
    return cfg_dim == (orig_dim if orig_dim is not None else padded_dim)


def validate_local_config_matches_sources(
    local_info: LocalCheckpointInfo,
    sources: dict[str, dict[str, Any]],
) -> None:
    """Validate local checkpoint `config.json` architecture metadata against routed shards and sources."""
    arch = _extract_model_arch_summary(local_info.config_json)
    if arch["has_num_hidden_layers"]:
        num_layers = _require_pos_int(arch["num_hidden_layers"], "num_hidden_layers")
        for lkey in local_info.routed_layer_shards:
            if lkey.isdigit() and not (0 <= int(lkey) < num_layers):
                raise ValueError(
                    f"Local checkpoint layer {lkey} outside config.json num_hidden_layers={num_layers}"
                )

    cfg_experts = _require_pos_int(arch["num_experts"], "num_experts") if arch["has_num_experts"] else None
    cfg_hidden = _require_pos_int(arch["hidden_size"], "hidden_size") if arch["has_hidden_size"] else None
    cfg_moe_inter = (
        _require_pos_int(arch["moe_intermediate_size"], "moe_intermediate_size")
        if arch["has_moe_intermediate_size"]
        else None
    )

    if cfg_experts is not None:
        for dk, src in sources.items():
            for lkey, sinfo in (src.get("shards") or {}).items():
                se = sinfo.get("num_experts")
                if se is not None and (isinstance(se, bool) or not isinstance(se, int) or se != cfg_experts):
                    raise ValueError(
                        f"Source {dk!r} layer {lkey} num_experts={se!r} != local config.json num_experts={cfg_experts}"
                    )

    for lkey, sp in sorted(local_info.routed_layer_shards.items()):
        hdr, _, _ = read_safetensors_header(sp)
        meta = dict(hdr.get("__metadata__", {}) or {})
        su_aliases = json.loads(meta.get("signs_alias_json", "{}"))
        orig_shapes = json.loads(meta.get("orig_shapes_json", "{}"))
        for k, v in sorted(hdr.items()):
            if k == "__metadata__" or not isinstance(v, dict):
                continue
            if k.endswith(".trellis") and len(v.get("shape") or ()) == 4:
                pfx = k[: -len(".trellis")]
            elif k.endswith(".trellis_flat"):
                pfx = k[: -len(".trellis_flat")]
            else:
                continue
            sr_sh = [int(d) for d in hdr[f"{pfx}.scales"]["shape"]]
            e_dim, n_dim = sr_sh[0], sr_sh[1]
            su_k = f"{pfx}.signs" if f"{pfx}.signs" in hdr else su_aliases.get(pfx)
            k_dim = int(hdr[su_k]["shape"][-1]) * 32 if su_k and su_k in hdr else 0
            if cfg_experts is not None and e_dim != cfg_experts:
                raise ValueError(
                    f"Local layer {lkey} {pfx}: shard num_experts={e_dim} != config.json num_experts={cfg_experts}"
                )
            osh = orig_shapes.get(pfx)
            o_n = int(osh[-2]) if isinstance(osh, list) and len(osh) >= 2 else None
            o_k = int(osh[-1]) if isinstance(osh, list) and len(osh) >= 2 else None
            role = pfx.rsplit(".", 1)[-1]
            if role in ("gate_proj", "up_proj", "w1", "w3"):
                if cfg_moe_inter is not None and not _dim_matches_padded(cfg_moe_inter, n_dim, o_n, 32):
                    raise ValueError(
                        f"Local layer {lkey} {pfx}: N={n_dim} conflicts with config.json "
                        f"moe_intermediate_size={cfg_moe_inter}"
                    )
                if cfg_hidden is not None and k_dim > 0 and not _dim_matches_padded(cfg_hidden, k_dim, o_k, 128):
                    raise ValueError(
                        f"Local layer {lkey} {pfx}: K={k_dim} conflicts with config.json hidden_size={cfg_hidden}"
                    )
            elif role in ("down_proj", "w2"):
                if cfg_hidden is not None and not _dim_matches_padded(cfg_hidden, n_dim, o_n, 32):
                    raise ValueError(
                        f"Local layer {lkey} {pfx}: N={n_dim} conflicts with config.json hidden_size={cfg_hidden}"
                    )
                if cfg_moe_inter is not None and k_dim > 0 and not _dim_matches_padded(cfg_moe_inter, k_dim, o_k, 128):
                    raise ValueError(
                        f"Local layer {lkey} {pfx}: K={k_dim} conflicts with config.json "
                        f"moe_intermediate_size={cfg_moe_inter}"
                    )
