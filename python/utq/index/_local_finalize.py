# SPDX-License-Identifier: Apache-2.0
"""Atomic hardlink/copy staging and zero-BF16 complete finalization for `--local-checkpoint`."""
from __future__ import annotations

import errno
import json
import os
import pathlib
import tempfile
from typing import Any

from .._core.paths import (
    assert_safe_output_file,
    copy_file_contained_atomic,
    read_safetensors_header,
    require_safe_rel_path,
    same_dir_path,
    write_json_atomic,
)
from ..pack import (
    UTQ_FEATURE_PER_EXPERT,
    finalize_utq_dir,
    verify_utq_dir,
)
from ..pack.notices import _copy_complete_metadata_files
from ._carrier import _verify_finalized_mix_shas
from ._local_base import LocalCheckpointInfo
from ._sanitize import _sanitize_recipe_for_hf

_HARDLINK_FALLBACK_ERRNOS = frozenset(
    getattr(errno, name)
    for name in ("EXDEV", "EPERM", "EACCES", "EMLINK", "EOPNOTSUPP", "ENOTSUP", "ENOSYS")
    if hasattr(errno, name)
)


def assert_disjoint_local_and_output(local_root: pathlib.Path, out_root: pathlib.Path) -> None:
    """Reject identical or nested `--local-checkpoint` and `-o/--output` directories."""
    lr = local_root.resolve()
    oroot = out_root.resolve()
    if same_dir_path(lr, oroot):
        raise ValueError(f"Output directory {oroot} must not equal --local-checkpoint {lr}")
    try:
        oroot.relative_to(lr)
        raise ValueError(f"Output directory {oroot} must not be nested inside --local-checkpoint {lr}")
    except ValueError as exc:
        if "must not be nested" in str(exc):
            raise
    try:
        lr.relative_to(oroot)
        raise ValueError(f"--local-checkpoint {lr} must not be nested inside output directory {oroot}")
    except ValueError as exc:
        if "must not be nested" in str(exc):
            raise


def link_or_copy_file_atomic(
    src_path: pathlib.Path,
    dst_path: pathlib.Path,
    *,
    out_root: pathlib.Path,
) -> str:
    """Hardlink immutable `src_path` to `dst_path` atomically, falling back to an isolated copy on `os.link` error."""
    assert_safe_output_file(dst_path, "local_stage_file", root=out_root)
    real_src = src_path.resolve()
    if not real_src.is_file():
        raise FileNotFoundError(f"Resolved local source file does not exist: {real_src}")

    if dst_path.is_file():
        try:
            if os.path.samefile(real_src, dst_path):
                return "hardlink"
        except OSError:
            pass

    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst_path.name}.link.", suffix=".tmp", dir=str(dst_path.parent))
    os.close(fd)
    link_tmp = pathlib.Path(tmp_name)
    linked = False
    try:
        link_tmp.unlink()
        try:
            os.link(real_src, link_tmp)
            linked = True
        except OSError as exc:
            if exc.errno not in _HARDLINK_FALLBACK_ERRNOS:
                raise
        if linked:
            # Never fall back to opening link_tmp for writing after os.link succeeded (would mutate real_src!).
            os.replace(link_tmp, dst_path)
            return "hardlink"
    except Exception:
        link_tmp.unlink(missing_ok=True)
        raise

    # Isolated atomic copy using a fresh exclusively created temp file.
    copy_fd, copy_name = tempfile.mkstemp(prefix=f".{dst_path.name}.copy.", suffix=".tmp", dir=str(dst_path.parent))
    copy_tmp = pathlib.Path(copy_name)
    try:
        with real_src.open("rb") as fin, os.fdopen(copy_fd, "wb") as fout:
            while True:
                chunk = fin.read(4 * 1024 * 1024)
                if not chunk:
                    break
                fout.write(chunk)
            fout.flush()
            os.fsync(fout.fileno())
        os.replace(copy_tmp, dst_path)
        return "copy"
    except Exception:
        copy_tmp.unlink(missing_ok=True)
        raise


def _check_complete_pre_finalize_shards(
    odir: pathlib.Path,
    expected_filenames: set[str],
) -> None:
    """Reject unexpected stray `.safetensors` files in `odir` while allowing verified complete auxiliaries."""
    expected_paths = [odir / fn for fn in sorted(expected_filenames)]
    extra = sorted(
        p.name
        for p in odir.glob("*.safetensors")
        if p.name not in expected_filenames and not any(same_dir_path(p, ep) for ep in expected_paths if ep.exists())
    )
    if extra:
        raise ValueError(
            f"Output directory {odir} contains unexpected shard(s) not in recipe or local checkpoint: {extra}; "
            "remove them or use a clean output directory."
        )


def _write_complete_seed_config(local_info: LocalCheckpointInfo, odir: pathlib.Path) -> None:
    """Write a minimal clean `utq_config.json` seed so `finalize_utq_dir` rebuilds routed manifests cleanly."""
    lcfg = local_info.utq_config
    seed: dict[str, Any] = {
        "packaging_mode": "complete",
        "passthrough_shards": list(local_info.passthrough_shards),
        "shard_sha256": {s: local_info.non_layer_shas[s] for s in local_info.passthrough_shards},
        "base_manifest_sha256": local_info.base_manifest_sha256,
    }
    for key in (
        "base_revision",
        "source_model_id",
        "base_model",
        "copied_metadata",
        "ple_source_manifest_sha256",
        "ple_embedding_dtype",
        "verbatim_passthrough_shards",
    ):
        val = lcfg.get(key)
        if val:
            seed[key] = val
    write_json_atomic(odir / "utq_config.json", seed)


def stage_and_finalize_local_complete(
    local_info: LocalCheckpointInfo,
    odir: pathlib.Path,
    *,
    recipe: dict[str, Any],
    recipe_sha: str,
    compat_fp: str,
    overlay_base_sha: str,
    expected_filenames: set[str],
    expected_shas: dict[str, str],
    expected_layer_ids: list[int] | None,
) -> dict[str, Any]:
    """Hardlink shared auxiliaries, copy mutable metadata & notices, run `finalize_utq_dir`, and verify."""
    assert_disjoint_local_and_output(local_info.root, odir)

    link_modes: dict[str, int] = {"hardlink": 0, "copy": 0}
    for sname in (*local_info.aux_utq_shards, *local_info.passthrough_shards):
        src_p = require_safe_rel_path(local_info.root, sname, "local_shared_shard")
        dst_p = odir / sname
        mode = link_or_copy_file_atomic(src_p, dst_p, out_root=odir)
        link_modes[mode] += 1
        expected_filenames.add(sname)
        expected_shas[sname] = local_info.non_layer_shas[sname]

    # Copy non-weight metadata and all validated base/PLE/third-party notices independently (never hardlink).
    _copy_complete_metadata_files(local_info.root, odir)
    copied_notices: list[str] = []
    for nname in local_info.notice_files:
        if copy_file_contained_atomic(local_info.root, odir, nname, "local_complete_notices", skip_if_same=True):
            copied_notices.append(nname)

    # Write sanitized provenance recipe preserving overlay base identity and pinned sidecar SHA.
    clean_recipe = _sanitize_recipe_for_hf(
        recipe, base_manifest_sha=overlay_base_sha, include_overlay_warnings=False
    )
    packaged_recipe_sha = str(clean_recipe["recipe_sha256"])
    write_json_atomic(odir / "utq_recipe.json", clean_recipe)

    _check_complete_pre_finalize_shards(odir, expected_filenames)
    _write_complete_seed_config(local_info, odir)

    base_rev = str(
        local_info.utq_config.get("base_revision")
        or clean_recipe.get("base_revision")
        or f"sha256:{local_info.base_manifest_sha256[:16]}"
    )
    extra_cfg: dict[str, Any] = {
        "base_model": str(local_info.utq_config.get("base_model") or clean_recipe.get("base_model") or ""),
        "compat_fingerprint": compat_fp,
        "recipe_sha256": packaged_recipe_sha,
    }
    if recipe_sha != packaged_recipe_sha:
        extra_cfg["input_recipe_sha256"] = recipe_sha
    finalize_utq_dir(
        odir,
        model_dir=None,
        base_revision=base_rev,
        expected_layers=expected_layer_ids,
        extra_config=extra_cfg,
    )
    _verify_finalized_mix_shas(odir, expected_shas)

    # Preserve distinct PLE/third-party notices in copied_notices manifest (finalize_utq_dir scans LICENSE/NOTICE only).
    cfg_p = odir / "utq_config.json"
    cfg_written = json.loads(cfg_p.read_text(encoding="utf-8"))
    if copied_notices:
        merged_notices = sorted(set(cfg_written.get("copied_notices") or []) | set(copied_notices))
        if merged_notices != list(cfg_written.get("copied_notices") or []):
            cfg_written["copied_notices"] = merged_notices
            write_json_atomic(cfg_p, cfg_written)

    # Verify per_expert_bpw feature matches actual emitted routed shards (added/dropped cleanly).
    has_flat = False
    for fn in sorted(expected_filenames):
        if fn in local_info.passthrough_shards:
            continue
        hdr, _, _ = read_safetensors_header(odir / fn)
        if any(k.endswith(".trellis_flat") for k in hdr if k != "__metadata__"):
            has_flat = True
            break
    req_feats = list(cfg_written.get("required_features") or [])
    if has_flat != (UTQ_FEATURE_PER_EXPERT in req_feats):
        raise ValueError(
            f"Finalized required_features mismatch: has_flat={has_flat}, required_features={req_feats}"
        )

    verify_utq_dir(odir, strict_align=True, verify_hashes=True)
    return {
        "hardlinked_files": link_modes["hardlink"],
        "copied_files": link_modes["copy"],
        "required_features": req_feats,
    }
