# SPDX-License-Identifier: Apache-2.0
"""Single-owner overlay base resolution, manifest hashing, and untrusted config key guards."""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
from dataclasses import dataclass
from typing import Any, Collection

from .env import env_allow_unverified_base, env_base_model_dir
from .paths import (
    assert_contained_file,
    assert_non_symlink_subdir,
    is_hf_hub_snapshot_blob,
    read_safetensors_header,
    require_safe_rel_path,
    validate_safe_rel_path,
)
from .target_coverage import select_unindexed_safetensors


OVERLAY_BUNDLED_SUBDIR = "base_weights"
_OVERLAY_SNAPSHOT_SUBDIRS = (OVERLAY_BUNDLED_SUBDIR,)


def is_overlay_hf_hub_snapshot_blob(
    mdir_res: pathlib.Path,
    cand: pathlib.Path,
    *,
    mdir: pathlib.Path | None = None,
    allowed_snapshot_subdirs: tuple[str, ...] = _OVERLAY_SNAPSHOT_SUBDIRS,
) -> bool:
    """0.1.0-compatible HF Hub snapshot blob predicate allowing canonical `base_weights/` subdirs."""
    return is_hf_hub_snapshot_blob(
        mdir_res, cand, mdir=mdir, allowed_snapshot_subdirs=allowed_snapshot_subdirs
    )


def validate_overlay_rel_path(
    mdir: pathlib.Path,
    rel_name: str,
    ctx: str,
    errors: list[str],
    *,
    allowed_snapshot_subdirs: tuple[str, ...] = _OVERLAY_SNAPSHOT_SUBDIRS,
) -> pathlib.Path | None:
    """0.1.0-compatible relative path validator allowing canonical HF Hub `base_weights/` blobs."""
    return validate_safe_rel_path(
        mdir, rel_name, ctx, errors, allowed_snapshot_subdirs=allowed_snapshot_subdirs
    )


@dataclass(frozen=True)
class OverlayPolicy:
    """Engine-specific opt-in surface for overlay base loading."""

    name: str
    allow_env_base_dir: bool = True
    allow_env_unverified_base: bool = True
    check_base_configs: bool = True
    allow_pruned_index_shards: bool = False
    use_non_expert_index: bool = True

    @property
    def allow_env_override(self) -> bool:
        """True when either `UTQ_BASE_MODEL_DIR` or `UTQ_ALLOW_UNVERIFIED_BASE` is honored."""
        return bool(self.allow_env_base_dir or self.allow_env_unverified_base)


POLICY_HF = OverlayPolicy(
    name="hf",
    allow_env_base_dir=True,
    allow_env_unverified_base=False,
    check_base_configs=True,
    allow_pruned_index_shards=False,
    use_non_expert_index=True,
)
POLICY_VLLM = OverlayPolicy(
    name="vllm",
    allow_env_base_dir=True,
    allow_env_unverified_base=True,
    check_base_configs=True,
    allow_pruned_index_shards=False,
    use_non_expert_index=True,
)
POLICY_MLX = OverlayPolicy(
    name="mlx",
    allow_env_base_dir=False,
    allow_env_unverified_base=False,
    check_base_configs=True,
    allow_pruned_index_shards=True,
    use_non_expert_index=False,
)


@dataclass(frozen=True)
class OverlayBase:
    """Validated overlay base checkpoint resolution result."""

    base_dir: pathlib.Path
    is_bundled_non_experts: bool
    manifest_sha256: str
    shards: tuple[pathlib.Path, ...]
    tensor_keys: frozenset[str]


def reject_untrusted_config_keys(
    cfg: dict[str, Any],
    *,
    ctx: str,
    forbidden: Collection[str],
) -> None:
    """Fail closed when untrusted checkpoint config carries forbidden loader-control keys."""
    bad = sorted(k for k in forbidden if k in cfg and cfg[k] is not None)
    if bad:
        raise ValueError(
            f"{ctx}: untrusted checkpoint config must not specify loader-control key(s): {bad}"
        )


def base_manifest_sha256(model_dir: str | pathlib.Path) -> str:
    """Compute canonical 64-hex SHA-256 header/config manifest digest of a base checkpoint (O(header))."""
    mdir = pathlib.Path(model_dir)
    h = hashlib.sha256()
    cfg_p = assert_contained_file(
        mdir, "config.json", "base_manifest_sha256", allowed_snapshot_subdirs=_OVERLAY_SNAPSHOT_SUBDIRS
    )
    assert_contained_file(
        mdir, "hf_quant_config.json", "base_manifest_sha256", allowed_snapshot_subdirs=_OVERLAY_SNAPSHOT_SUBDIRS
    )
    if cfg_p is not None:
        h.update(b"config.json\x00")
        h.update(cfg_p.read_bytes())
    idx_p = assert_contained_file(
        mdir,
        "model.safetensors.index.json",
        "base_manifest_sha256",
        allowed_snapshot_subdirs=_OVERLAY_SNAPSHOT_SUBDIRS,
    )
    if idx_p is not None:
        h.update(b"index.json\x00")
        h.update(idx_p.read_bytes())
        wmap: dict[str, Any] = {}
        try:
            parsed_idx = json.loads(idx_p.read_text(encoding="utf-8"))
            if isinstance(parsed_idx, dict) and isinstance(parsed_idx.get("weight_map"), dict):
                wmap = parsed_idx["weight_map"]
        except Exception:
            wmap = {}
        for sname in sorted(set(str(v) for v in wmap.values())):
            sp = require_safe_rel_path(
                mdir,
                sname,
                "base_manifest_sha256",
                allowed_snapshot_subdirs=_OVERLAY_SNAPSHOT_SUBDIRS,
            )
            if sp.is_file():
                try:
                    hdr, ds, fsz = read_safetensors_header(sp)
                    h.update(f"{sname}:{fsz}:{ds}\n".encode("utf-8"))
                    h.update(json.dumps(hdr, sort_keys=True, separators=(",", ":")).encode("utf-8"))
                except Exception:
                    h.update(f"{sname}:{sp.stat().st_size}\n".encode("utf-8"))
    else:
        for sp in sorted(mdir.glob("*.safetensors")):
            safe_sp = require_safe_rel_path(
                mdir,
                sp.name,
                "base_manifest_sha256",
                allowed_snapshot_subdirs=_OVERLAY_SNAPSHOT_SUBDIRS,
            )
            if not safe_sp.is_file():
                continue
            try:
                hdr, ds, fsz = read_safetensors_header(safe_sp)
                h.update(f"{safe_sp.name}:{fsz}:{ds}\n".encode("utf-8"))
                h.update(json.dumps(hdr, sort_keys=True, separators=(",", ":")).encode("utf-8"))
            except Exception:
                h.update(f"{safe_sp.name}:{safe_sp.stat().st_size}\n".encode("utf-8"))
    return h.hexdigest()


def complete_base_manifest_sha256(
    base_header_sha256: str, passthrough_shard_sha256: dict[str, str]
) -> str:
    """Bind a base header manifest digest to streaming SHA-256 content hashes of complete-mode passthrough shards."""
    h = hashlib.sha256()
    h.update(f"{base_header_sha256}\n".encode("utf-8"))
    for sname in sorted(passthrough_shard_sha256):
        h.update(f"passthrough:{sname}:{passthrough_shard_sha256[sname]}\n".encode("utf-8"))
    return h.hexdigest()


def checkpoint_fingerprint(model_dir: str | pathlib.Path) -> str:
    """Fast O(header) 16-hex content fingerprint of a checkpoint directory (never reads weight payloads)."""
    return base_manifest_sha256(model_dir)[:16]


def list_overlay_base_shards(
    base_dir: str | pathlib.Path,
    *,
    allow_pruned_index_shards: bool = False,
    use_non_expert_index: bool = True,
) -> tuple[list[pathlib.Path], set[str]]:
    """Return `(ordered_shard_paths, all_tensor_keys)` for an overlay base directory (pure stdlib).

    Honors `non_expert_index.json` (when `use_non_expert_index=True`) or
    `model.safetensors.index.json` when present (validating safe relative paths with zero
    traversal), falling back to sorted `*.safetensors` in `base_dir` only when no index file is
    present. When `allow_pruned_index_shards=True`, pruned shards absent from disk are skipped
    after path-containment validation (used by `POLICY_MLX`).
    """
    bdir = pathlib.Path(base_dir).expanduser()
    for cfg_name in ("config.json", "hf_quant_config.json"):
        assert_contained_file(
            bdir, cfg_name, "overlay base dir", allowed_snapshot_subdirs=_OVERLAY_SNAPSHOT_SUBDIRS
        )
    shard_paths: list[pathlib.Path] = []
    seen_rel: set[str] = set()
    index_keys: set[str] | None = None

    idx_names = (
        ("non_expert_index.json", "model.safetensors.index.json")
        if use_non_expert_index
        else ("model.safetensors.index.json",)
    )
    for idx_name in idx_names:
        idx_p = assert_contained_file(
            bdir,
            idx_name,
            f"overlay index {idx_name}",
            allowed_snapshot_subdirs=_OVERLAY_SNAPSHOT_SUBDIRS,
        )
        if idx_p is None:
            continue
        raw = json.loads(idx_p.read_text(encoding="utf-8"))
        wm = raw.get("weight_map")
        if not isinstance(wm, dict) or not wm:
            raise ValueError(f"Invalid or empty weight_map in overlay index {idx_p}")
        index_keys = set()
        for tname, rel in wm.items():
            index_keys.add(str(tname))
            rel_s = str(rel)
            if rel_s in seen_rel:
                continue
            errs: list[str] = []
            cand = validate_safe_rel_path(
                bdir,
                rel_s,
                f"overlay index {idx_name}",
                errs,
                allowed_snapshot_subdirs=_OVERLAY_SNAPSHOT_SUBDIRS,
            )
            if errs or cand is None:
                raise ValueError("; ".join(errs) if errs else f"Unsafe shard path {rel_s!r} in {idx_p}")
            if not cand.is_file():
                if allow_pruned_index_shards:
                    seen_rel.add(rel_s)
                    continue
                raise FileNotFoundError(f"Overlay base shard missing: {cand}")
            seen_rel.add(rel_s)
            shard_paths.append(cand)
        break

    if index_keys is None and not shard_paths:
        for sname in select_unindexed_safetensors(bdir, allowed_snapshot_subdirs=_OVERLAY_SNAPSHOT_SUBDIRS):
            cand = bdir / sname
            if cand.is_file():
                errs = []
                safe = validate_safe_rel_path(
                    bdir,
                    sname,
                    "overlay base dir",
                    errs,
                    allowed_snapshot_subdirs=_OVERLAY_SNAPSHOT_SUBDIRS,
                )
                if errs or safe is None:
                    raise ValueError("; ".join(errs) if errs else f"Unsafe shard path {cand}")
                shard_paths.append(safe)

    all_keys: set[str] = set()
    for sp in shard_paths:
        hdr, _, _ = read_safetensors_header(sp)
        for k in hdr:
            if k != "__metadata__":
                all_keys.add(str(k))
    if index_keys is not None and not allow_pruned_index_shards:
        missing = sorted(index_keys - all_keys)
        if missing:
            raise ValueError(
                f"Overlay base index references {len(missing)} missing tensor(s) in {bdir} "
                f"(first 5: {missing[:5]})"
            )
    return shard_paths, all_keys


def verify_overlay_base_manifest(
    utq_cfg: dict[str, Any],
    base_dir: str | pathlib.Path,
    *,
    is_bundled_non_experts: bool = False,
    allow_unverified_base: bool = False,
    allow_env_unverified_hint: bool = True,
) -> str:
    """Verify overlay base directory header/config digest against `utq_config.json` SHA-256 pin.

    When `is_bundled_non_experts=True`, checks `base_weights_manifest_sha256` first (if
    present) and falls back to `base_manifest_sha256`. Fails closed with `ValueError` on missing,
    malformed, or mismatched 64-hex pin unless `allow_unverified_base=True`.
    """
    bdir = pathlib.Path(base_dir).expanduser()
    actual = base_manifest_sha256(bdir)
    if allow_unverified_base:
        return actual

    pin_key = "base_manifest_sha256"
    expected_raw = utq_cfg.get("base_manifest_sha256")
    if is_bundled_non_experts and "base_weights_manifest_sha256" in utq_cfg:
        pin_key = "base_weights_manifest_sha256"
        expected_raw = utq_cfg.get("base_weights_manifest_sha256")

    override_hint = (
        "(pass allow_unverified_base=True or set UTQ_ALLOW_UNVERIFIED_BASE=1 to override)."
        if allow_env_unverified_hint
        else "(pass allow_unverified_base=True explicitly to override)."
    )
    if not isinstance(expected_raw, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", expected_raw.strip()):
        raise ValueError(
            f"UTQ overlay checkpoint missing or malformed 64-hex {pin_key!r} pin: {expected_raw!r} "
            f"{override_hint}"
        )
    expected = expected_raw.strip().lower()
    if actual.lower() != expected:
        raise ValueError(
            f"UTQ overlay base manifest SHA-256 mismatch for {bdir}: "
            f"expected {pin_key}={expected!r}, got {actual!r} {override_hint}"
        )
    return actual


def resolve_overlay_base_dir(
    model_dir: str | pathlib.Path,
    explicit_base_dir: str | pathlib.Path | None = None,
    *,
    allow_pruned_index_shards: bool = False,
    use_non_expert_index: bool = True,
    allow_env_base_dir_hint: bool = True,
) -> pathlib.Path:
    """Resolve the non-expert base weight directory for a `packaging_mode='overlay'` UTQ checkpoint.

    Resolution order (fail-closed):
      1. `explicit_base_dir` (if provided) — must exist and contain `.safetensors` shards.
      2. Bundled `<model_dir>/base_weights` — must be a real (non-symlink) directory contained
         within `<model_dir>` and contain `.safetensors` shards.
      3. Otherwise raises `ValueError` (never silently loads partial weights).
    """
    mdir = pathlib.Path(model_dir).expanduser()
    if explicit_base_dir is not None and str(explicit_base_dir).strip():
        cand = pathlib.Path(explicit_base_dir).expanduser()
        if not cand.is_dir():
            raise FileNotFoundError(f"UTQ overlay base directory does not exist: {cand}")
        shards, _ = list_overlay_base_shards(
            cand,
            allow_pruned_index_shards=allow_pruned_index_shards,
            use_non_expert_index=use_non_expert_index,
        )
        if not shards:
            raise ValueError(f"UTQ overlay base directory contains no .safetensors shards: {cand}")
        return cand

    bundled = assert_non_symlink_subdir(
        mdir,
        "base_weights",
        "overlay base_weights",
        allow_env_hint=allow_env_base_dir_hint,
    )
    if bundled is not None:
        shards, _ = list_overlay_base_shards(
            bundled,
            allow_pruned_index_shards=allow_pruned_index_shards,
            use_non_expert_index=use_non_expert_index,
        )
        if not shards:
            raise ValueError(f"Bundled overlay directory {bundled} contains no .safetensors shards")
        return bundled

    base_dir_hint = (
        "explicit base_dir / UTQ_BASE_MODEL_DIR" if allow_env_base_dir_hint else "explicit base_dir"
    )
    raise ValueError(
        f"UTQ overlay checkpoint {mdir} has packaging_mode='overlay' without a bundled "
        f"'base_weights/' directory or {base_dir_hint} "
        "(either include base_weights/ or assemble via `utq finalize --base-dir <base_dir>`)."
    )


def open_overlay_base(
    model_dir: str | pathlib.Path,
    utq_cfg: dict[str, Any],
    *,
    explicit_base_dir: str | pathlib.Path | None = None,
    allow_unverified_base: bool = False,
    policy: OverlayPolicy = POLICY_HF,
) -> OverlayBase:
    """Resolve, containment-check, and pin-verify an overlay base checkpoint in one call."""
    eff_explicit = explicit_base_dir
    if (eff_explicit is None or not str(eff_explicit).strip()) and policy.allow_env_base_dir:
        eff_explicit = env_base_model_dir()
    eff_allow_unverified = bool(allow_unverified_base) or (
        policy.allow_env_unverified_base and env_allow_unverified_base()
    )
    base_dir = resolve_overlay_base_dir(
        model_dir,
        explicit_base_dir=eff_explicit,
        allow_pruned_index_shards=policy.allow_pruned_index_shards,
        use_non_expert_index=policy.use_non_expert_index,
        allow_env_base_dir_hint=policy.allow_env_base_dir,
    )
    is_bundled = eff_explicit is None or not str(eff_explicit).strip()
    if policy.check_base_configs:
        for cfg_name in ("config.json", "hf_quant_config.json"):
            assert_contained_file(
                base_dir,
                cfg_name,
                f"overlay {policy.name}",
                allowed_snapshot_subdirs=_OVERLAY_SNAPSHOT_SUBDIRS,
            )
    shards, keys = list_overlay_base_shards(
        base_dir,
        allow_pruned_index_shards=policy.allow_pruned_index_shards,
        use_non_expert_index=policy.use_non_expert_index,
    )
    digest = verify_overlay_base_manifest(
        utq_cfg,
        base_dir,
        is_bundled_non_experts=is_bundled,
        allow_unverified_base=eff_allow_unverified,
        allow_env_unverified_hint=policy.allow_env_unverified_base,
    )
    return OverlayBase(
        base_dir=base_dir,
        is_bundled_non_experts=is_bundled,
        manifest_sha256=digest,
        shards=tuple(shards),
        tensor_keys=frozenset(keys),
    )


__all__ = [
    "OVERLAY_BUNDLED_SUBDIR",
    "OverlayBase",
    "OverlayPolicy",
    "POLICY_HF",
    "POLICY_MLX",
    "POLICY_VLLM",
    "base_manifest_sha256",
    "checkpoint_fingerprint",
    "complete_base_manifest_sha256",
    "is_overlay_hf_hub_snapshot_blob",
    "list_overlay_base_shards",
    "open_overlay_base",
    "reject_untrusted_config_keys",
    "resolve_overlay_base_dir",
    "validate_overlay_rel_path",
    "verify_overlay_base_manifest",
]
