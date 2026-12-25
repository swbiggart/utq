# SPDX-License-Identifier: Apache-2.0
"""External shared DeepSeek-V4.1 Engram shard discovery, trust validation, and CLI arg extraction."""
from __future__ import annotations

import json
import pathlib
import re
import shlex
from typing import Any

from .._core.env import env_bool, env_str
from .._core.paths import (
    assert_contained_file,
    assert_non_symlink_subdir,
    read_safetensors_header,
    require_safe_rel_path,
)
from .ds41_engram import (
    _ENGRAM_BIAS_RX,
    _ENGRAM_SCALE_RX,
    _ENGRAM_WEIGHT_RX,
    _is_strict_int,
    is_ds41_engram_key,
    prepare_mlx_engram_offload,
)
from .ple_fp8 import _find_model_layers

_DEFAULT_DS41_BASE_REPO = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
_SAFE_REPO_PART_RX = re.compile(r"^[A-Za-z0-9._-]+$")


def expected_engram_layer_ids(raw_cfg: dict[str, Any] | None) -> tuple[int, ...]:
    """Return sorted unique DeepSeek-V4.1 `engram_layer_ids` declared in `config.json`."""
    if not isinstance(raw_cfg, dict):
        return ()
    text_cfg = raw_cfg.get("text_config")
    raw_ids = text_cfg.get("engram_layer_ids") if isinstance(text_cfg, dict) else None
    if raw_ids is None:
        raw_ids = raw_cfg.get("engram_layer_ids")
    if not isinstance(raw_ids, (list, tuple)):
        return ()
    out: set[int] = set()
    for v in raw_ids:
        if _is_strict_int(v) and v >= 0:
            out.add(int(v))
    return tuple(sorted(out))


def _parse_engram_key_slot(key: str) -> tuple[int, str] | None:
    mw = _ENGRAM_WEIGHT_RX.match(key)
    if mw is not None:
        return int(mw.group(1)), "weight"
    ms = _ENGRAM_SCALE_RX.match(key)
    if ms is not None:
        return int(ms.group(1)), "scale"
    mb = _ENGRAM_BIAS_RX.match(key)
    if mb is not None:
        return int(mb.group(1)), "bias"
    return None


def _parse_hf_repo_parts(raw_repo: Any) -> tuple[str, str] | None:
    if not isinstance(raw_repo, str):
        return None
    parts = raw_repo.strip().split("/")
    if len(parts) != 2:
        return None
    org, name = parts
    if not org or not name or org in (".", "..") or name in (".", ".."):
        return None
    if not _SAFE_REPO_PART_RX.match(org) or not _SAFE_REPO_PART_RX.match(name):
        return None
    return org, name


def _safe_base_repo(utq_cfg: dict[str, Any]) -> str:
    parsed = _parse_hf_repo_parts(utq_cfg.get("base_model"))
    return f"{parsed[0]}/{parsed[1]}" if parsed is not None else _DEFAULT_DS41_BASE_REPO


def _scan_engram_shards_in_dir(search_dir: pathlib.Path) -> tuple[list[pathlib.Path], set[int]]:
    """Discover safetensors shards holding `.engram.embed.` weights inside `search_dir` (O(header) only)."""
    if not search_dir.is_dir():
        return [], set()

    cand_paths: list[pathlib.Path] = []
    idx_file = assert_contained_file(search_dir, "model.safetensors.index.json", "engram index")
    if idx_file is not None:
        idx_data = json.loads(idx_file.read_text(encoding="utf-8"))
        wmap = idx_data.get("weight_map") if isinstance(idx_data, dict) else None
        if isinstance(wmap, dict):
            seen_rel: set[str] = set()
            for k, rel in wmap.items():
                if isinstance(k, str) and isinstance(rel, str) and is_ds41_engram_key(k):
                    seen_rel.add(rel)
            for rel in sorted(seen_rel):
                sp = require_safe_rel_path(search_dir, rel, "engram shard")
                if sp.is_file():
                    cand_paths.append(sp)

    if not cand_paths:
        for p in sorted(search_dir.glob("*.safetensors")):
            sp = require_safe_rel_path(search_dir, p.name, "engram shard")
            if sp.is_file():
                cand_paths.append(sp)

    found_shards: list[pathlib.Path] = []
    found_layers: set[int] = set()
    for sp in cand_paths:
        try:
            hdr, _, _ = read_safetensors_header(sp)
        except Exception:
            continue
        shard_has_engram = False
        for k, info in hdr.items():
            if k == "__metadata__" or not isinstance(info, dict):
                continue
            slot = _parse_engram_key_slot(str(k))
            if slot is not None:
                shard_has_engram = True
                if slot[1] == "weight":
                    found_layers.add(slot[0])
        if shard_has_engram:
            found_shards.append(sp)
    return found_shards, found_layers


def _iter_local_engram_candidates(mdir: pathlib.Path, utq_cfg: dict[str, Any]) -> list[pathlib.Path]:
    """Return strictly local, contained candidate directories that may hold shared DS4.1 Engram shards."""
    repo_parts = _parse_hf_repo_parts(utq_cfg.get("base_model")) or _parse_hf_repo_parts(_DEFAULT_DS41_BASE_REPO)
    if repo_parts is None:
        return []
    org, repo_name = repo_parts
    cands: list[pathlib.Path] = []
    seen: set[pathlib.Path] = set()
    try:
        seen.add(mdir.resolve())
    except OSError:
        pass

    def _add(trust_root: pathlib.Path, subdir_name: str) -> None:
        try:
            cand = assert_non_symlink_subdir(trust_root, subdir_name, "engram candidate")
        except ValueError:
            return
        if cand is None:
            return
        try:
            res = cand.resolve()
        except OSError:
            return
        if res not in seen:
            seen.add(res)
            cands.append(cand)

    # 1. Sibling directories contained strictly under `mdir.parent`.
    parent = mdir.parent
    for sib_name in (f"{repo_name}-Engram", repo_name):
        _add(parent, sib_name)

    # 2. Local Hugging Face Hub cache snapshots contained strictly under `snapshots/` (offline only).
    hf_hub_env = env_str("HF_HUB_CACHE")
    hf_home_env = env_str("HF_HOME")
    if hf_hub_env:
        hub_dir = pathlib.Path(hf_hub_env).expanduser()
    elif hf_home_env:
        hub_dir = pathlib.Path(hf_home_env).expanduser() / "hub"
    else:
        hub_dir = pathlib.Path.home() / ".cache" / "huggingface" / "hub"

    repo_cache = hub_dir / f"models--{org}--{repo_name}"
    try:
        snaps_dir = assert_non_symlink_subdir(repo_cache, "snapshots", "engram snapshots")
    except ValueError:
        snaps_dir = None
    if snaps_dir is not None:
        try:
            refs_dir = assert_non_symlink_subdir(repo_cache, "refs", "engram refs")
            ref_main = assert_contained_file(refs_dir, "main", "engram ref main") if refs_dir is not None else None
        except ValueError:
            ref_main = None
        if ref_main is not None:
            try:
                sha = ref_main.read_text(encoding="utf-8").strip()
                if sha and _SAFE_REPO_PART_RX.match(sha) and sha not in (".", ".."):
                    _add(snaps_dir, sha)
            except OSError:
                pass
        try:
            snap_entries = [p for p in snaps_dir.iterdir() if p.is_dir()]
            snap_entries.sort(key=lambda p: p.stat().st_mtime, reverse=True)
            for snap in snap_entries:
                _add(snaps_dir, snap.name)
        except OSError:
            pass
    return cands


def resolve_ds41_engram_shards(
    mdir: pathlib.Path,
    utq_cfg: dict[str, Any],
    *,
    raw_cfg: dict[str, Any] | None = None,
    existing_engram_layers: set[int] | None = None,
    engram_dir: str | pathlib.Path | None = None,
) -> list[pathlib.Path]:
    """Resolve external shared DeepSeek-V4.1 Engram shards when a checkpoint omits them."""
    expected = set(expected_engram_layer_ids(raw_cfg))
    if not expected:
        return []
    missing = expected - set(existing_engram_layers or ())
    if not missing:
        return []

    explicit_str: str | None = None
    if engram_dir is not None:
        cleaned = str(engram_dir).strip()
        if not cleaned:
            raise ValueError("Explicit engram_dir / --engram-dir must not be empty.")
        explicit_str = cleaned
    else:
        env_val = env_str("UTQ_ENGRAM_DIR")
        if env_val:
            explicit_str = env_val

    if explicit_str is not None:
        exp_path = pathlib.Path(explicit_str).expanduser()
        if not exp_path.is_dir():
            raise FileNotFoundError(
                f"Configured DeepSeek-V4.1 Engram directory (--engram-dir / UTQ_ENGRAM_DIR) does not exist "
                f"or is not a directory: {exp_path}"
            )
        shards, found = _scan_engram_shards_in_dir(exp_path)
        still_missing = sorted(missing - found)
        if still_missing:
            raise FileNotFoundError(
                f"DeepSeek-V4.1 Engram directory {exp_path} is missing Engram layer(s) {still_missing} "
                f"(found layers {sorted(found)} across {len(shards)} shard(s))."
            )
        return shards

    searched: list[str] = []
    if env_bool("UTQ_ENGRAM_AUTO_DISCOVER", True):
        for cand in _iter_local_engram_candidates(mdir, utq_cfg):
            searched.append(str(cand))
            try:
                shards, found = _scan_engram_shards_in_dir(cand)
            except (OSError, ValueError, json.JSONDecodeError):
                continue
            if missing <= found:
                return shards

    safe_repo = _safe_base_repo(utq_cfg)
    dl_cmd = (
        f"hf download {shlex.quote(safe_repo)} "
        "model-00047-of-00048.safetensors model-00048-of-00048.safetensors "
        "model.safetensors.index.json --local-dir ./models/DeepSeek-V4.1-Flash-1214-Engram"
    )
    searched_note = f" Checked: {', '.join(searched)}." if searched else ""
    raise FileNotFoundError(
        f"DeepSeek-V4.1 checkpoint {mdir} omits external Engram table(s) for layer(s) {sorted(missing)}.{searched_note} "
        f"Download the shared Engram shards once:\n  {dl_cmd}\n"
        "Then pass --engram-dir ./models/DeepSeek-V4.1-Flash-1214-Engram or set UTQ_ENGRAM_DIR."
    )


def extract_omlx_engram_dir_arg(arguments: list[str]) -> tuple[str | None, list[str]]:
    """Strip UTQ-owned `--engram-dir` from forwarded oMLX CLI arguments (stops at `--`)."""
    from .._cli_util import CliUsageError

    engram_dir: str | None = None
    forwarded: list[str] = []
    i, n = 0, len(arguments)
    while i < n:
        tok = arguments[i]
        if tok == "--":
            forwarded.extend(arguments[i:])
            break
        if tok == "--engram-dir":
            if i + 1 >= n:
                raise CliUsageError("--engram-dir requires a directory path")
            val = arguments[i + 1].strip()
            if not val or val == "--" or val.startswith("-"):
                raise CliUsageError(f"--engram-dir requires a directory path, got {arguments[i + 1]!r}")
            engram_dir = val
            i += 2
            continue
        if tok.startswith("--engram-dir="):
            val = tok.split("=", 1)[1].strip()
            if not val or val == "--" or val.startswith("-"):
                raise CliUsageError(f"--engram-dir requires a directory path, got {val!r}")
            engram_dir = val
            i += 1
            continue
        forwarded.append(tok)
        i += 1
    return engram_dir, forwarded


def attach_external_mlx_engram(
    model: Any,
    mdir: pathlib.Path,
    utq_cfg: dict[str, Any],
    raw_cfg: dict[str, Any],
    local_shards: list[pathlib.Path],
    *,
    engram_dir: str | pathlib.Path | None = None,
) -> set[int]:
    """Validate local Engram descriptor completeness and bind missing external layers in `utq.mlx`."""
    expected = set(expected_engram_layer_ids(raw_cfg))
    if not expected:
        return set()

    local_slots: dict[int, set[str]] = {}
    seen_slots: set[tuple[int, str]] = set()
    for sp in local_shards:
        if not sp.is_file():
            continue
        hdr, _, _ = read_safetensors_header(sp)
        for k, info in hdr.items():
            if k == "__metadata__" or not isinstance(info, dict):
                continue
            slot = _parse_engram_key_slot(str(k))
            if slot is None:
                continue
            if slot in seen_slots:
                raise ValueError(f"Duplicate local DS4.1 Engram descriptor for layer {slot[0]} ({slot[1]}): {k!r}")
            seen_slots.add(slot)
            local_slots.setdefault(slot[0], set()).add(slot[1])

    for lid, kinds in sorted(local_slots.items()):
        if "weight" not in kinds:
            raise ValueError(
                f"Incomplete local DS4.1 Engram layer {lid}: found {sorted(kinds)} without '.weight'"
            )

    local_weight_layers = {lid for lid, kinds in local_slots.items() if "weight" in kinds}
    missing = expected - local_weight_layers
    if missing:
        ext_shards = resolve_ds41_engram_shards(
            mdir, utq_cfg, raw_cfg=raw_cfg, existing_engram_layers=local_weight_layers, engram_dir=engram_dir,
        )
        prepare_mlx_engram_offload(model, ext_shards, force_offload=True, allowed_layers=missing)

    layers = _find_model_layers(model)
    missing_skel = sorted(
        lid for lid in expected
        if lid >= len(layers) or getattr(layers[lid], "engram", None) is None
        or not hasattr(getattr(layers[lid], "engram"), "embed")
    )
    if missing_skel:
        raise ValueError(f"DS4.1 MLX skeleton missing engram.embed module(s) for layer(s) {missing_skel}")
    return expected


def scan_omlx_base_shards(
    base_shards: list[pathlib.Path],
) -> tuple[dict[str, pathlib.Path], dict[str, tuple[pathlib.Path, int, dict[str, Any]]]]:
    """Scan passthrough and overlay safetensors headers for oMLX, rejecting duplicate Engram keys."""
    base_key_to_path: dict[str, pathlib.Path] = {}
    local_engram_meta: dict[str, tuple[pathlib.Path, int, dict[str, Any]]] = {}
    for sp in base_shards:
        if not sp.is_file():
            raise FileNotFoundError(f"Missing DS4.1 passthrough shard: {sp}")
        hdr, poff, _ = read_safetensors_header(sp)
        for k, info in hdr.items():
            if k == "__metadata__":
                continue
            ks = str(k)
            if is_ds41_engram_key(ks):
                if not isinstance(info, dict):
                    raise ValueError(f"Malformed local DS4.1 Engram descriptor for key {ks!r} in {sp}")
                if ks in local_engram_meta:
                    raise ValueError(f"Duplicate local DS4.1 Engram key across shards: {ks!r}")
                local_engram_meta[ks] = (sp, poff, info)
            base_key_to_path[ks] = sp
    return base_key_to_path, local_engram_meta


def collect_omlx_engram_descriptors(
    mdir: pathlib.Path,
    utq_cfg: dict[str, Any],
    raw_cfg: dict[str, Any],
    base_key_to_path: dict[str, pathlib.Path],
    local_engram_meta: dict[str, tuple[pathlib.Path, int, dict[str, Any]]],
    *,
    engram_dir: str | pathlib.Path | None = None,
) -> tuple[dict[str, pathlib.Path], dict[str, tuple[pathlib.Path, int, dict[str, Any]]]]:
    """Collect unique, validated local + external Engram descriptors for oMLX without touching `base_key_to_path`."""
    engram_key_to_path: dict[str, pathlib.Path] = {}
    engram_meta: dict[str, tuple[pathlib.Path, int, dict[str, Any]]] = {}
    local_slots: dict[int, set[str]] = {}
    seen_slots: set[tuple[int, str]] = set()

    for ks, meta_entry in local_engram_meta.items():
        slot = _parse_engram_key_slot(ks)
        if slot is None:
            continue
        if slot in seen_slots:
            raise ValueError(f"Duplicate local DS4.1 Engram descriptor for layer {slot[0]} ({slot[1]}): {ks!r}")
        seen_slots.add(slot)
        local_slots.setdefault(slot[0], set()).add(slot[1])
        engram_key_to_path[ks] = base_key_to_path[ks]
        engram_meta[ks] = meta_entry

    for lid, kinds in sorted(local_slots.items()):
        if "weight" not in kinds:
            raise ValueError(
                f"Incomplete local DS4.1 Engram layer {lid}: found {sorted(kinds)} without '.weight'"
            )

    expected = set(expected_engram_layer_ids(raw_cfg))
    local_weight_layers = {lid for lid, kinds in local_slots.items() if "weight" in kinds}
    missing = expected - local_weight_layers
    if not missing:
        return engram_key_to_path, engram_meta

    ext_shards = resolve_ds41_engram_shards(
        mdir, utq_cfg, raw_cfg=raw_cfg, existing_engram_layers=local_weight_layers, engram_dir=engram_dir,
    )
    ext_slots: dict[int, set[str]] = {}
    for sp in ext_shards:
        hdr, poff, _ = read_safetensors_header(sp)
        for k, info in hdr.items():
            if k == "__metadata__" or not isinstance(info, dict):
                continue
            ks = str(k)
            slot = _parse_engram_key_slot(ks)
            if slot is None or slot[0] not in missing:
                continue
            if slot in seen_slots:
                raise ValueError(f"Duplicate external DS4.1 Engram descriptor for layer {slot[0]} ({slot[1]}): {ks!r}")
            seen_slots.add(slot)
            ext_slots.setdefault(slot[0], set()).add(slot[1])
            engram_key_to_path[ks] = sp
            engram_meta[ks] = (sp, poff, info)

    for lid, kinds in sorted(ext_slots.items()):
        if "weight" not in kinds:
            raise ValueError(
                f"Incomplete external DS4.1 Engram layer {lid}: found {sorted(kinds)} without '.weight'"
            )
    return engram_key_to_path, engram_meta
