# SPDX-License-Identifier: Apache-2.0
"""Base checkpoint identity verification and pinned remote shard validation for `utq.index`."""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
from typing import Any, Callable

from .._core.env import env_str
from .._core.overlay import base_manifest_sha256 as compute_base_manifest_sha256
from .._core.paths import read_safetensors_header, require_safe_rel_path
from .._core.shard import _scan_checkpoint_shard_keys, layer_weight_content_fingerprint
from .range_io import _RangeShardSource

_HEX64_RX = re.compile(r"[0-9a-f]{64}")
_WFP_STRICT_RX = re.compile(r"(?:[0-9a-f]{16,64}|empty)")
_MAX_INLINE_REMOTE_HASH_BYTES = 16 * 1024 * 1024


def _resolve_auth_token(hf_token: str | bool | None) -> str | None:
    """Resolve an effective HF bearer token matching `huggingface_hub` semantics (`False` disables auth)."""
    if hf_token is False:
        return None
    if isinstance(hf_token, str):
        return hf_token or None
    try:
        from huggingface_hub.utils import get_token_to_send

        tok = get_token_to_send(hf_token)
        if isinstance(tok, str) and tok:
            return tok
    except Exception:
        pass
    try:
        from huggingface_hub import get_token

        tok = get_token()
        if isinstance(tok, str) and tok:
            return tok
    except Exception:
        pass
    return env_str("HF_TOKEN") or env_str("HUGGING_FACE_HUB_TOKEN") or None


def _compute_validated_base_dir_sha(base_dir: str | pathlib.Path) -> str:
    """Validate `--base-dir` holds real readable safetensors weight shards and return its manifest SHA-256."""
    bpath = pathlib.Path(base_dir).expanduser()
    if not bpath.is_dir():
        raise ValueError(f"Invalid --base-dir {base_dir!r}: directory does not exist")

    idx_p = bpath / "model.safetensors.index.json"
    has_readable_shard = False
    if idx_p.is_file():
        try:
            idx_doc = json.loads(idx_p.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"Invalid --base-dir {base_dir!r}: unreadable model.safetensors.index.json ({exc})") from exc
        wmap = idx_doc.get("weight_map") if isinstance(idx_doc, dict) else None
        if not isinstance(wmap, dict) or not wmap:
            raise ValueError(f"Invalid --base-dir {base_dir!r}: model.safetensors.index.json has empty weight_map")
        for sname in sorted({str(v) for v in wmap.values() if isinstance(v, str)}):
            try:
                sp = require_safe_rel_path(bpath, sname, "base_dir")
                if sp.is_file():
                    read_safetensors_header(sp)
                    has_readable_shard = True
                    break
            except Exception:
                continue
        if not has_readable_shard:
            raise ValueError(
                f"Invalid --base-dir {base_dir!r}: model.safetensors.index.json references no readable shard on disk"
            )
    else:
        for sp in sorted(bpath.glob("*.safetensors")):
            if not sp.is_file():
                continue
            try:
                read_safetensors_header(sp)
                has_readable_shard = True
                break
            except Exception:
                continue
        if not has_readable_shard:
            raise ValueError(
                f"Invalid --base-dir {base_dir!r}: expected valid model.safetensors.index.json "
                "or at least one readable *.safetensors shard"
            )

    return compute_base_manifest_sha256(bpath)


def _verify_base_dir_identity(
    base_dir: str | pathlib.Path,
    layer_metas: list[tuple[str, dict[str, Any]]],
    *,
    base_cache: dict[str, Any] | None = None,
) -> None:
    """Validate EVERY shard's `model_fingerprint` and per-layer `weight_content_fp` against `base_dir`."""
    if not layer_metas:
        raise ValueError(
            f"Cannot certify against --base-dir {base_dir!r}: no per-layer shard metadata available for verification"
        )
    bpath = pathlib.Path(base_dir).expanduser()
    cache = base_cache if base_cache is not None else {}
    bkey = str(bpath.resolve())
    if cache.get("base_key") != bkey:
        cache.clear()
        cache["base_key"] = bkey
        cache["base_hdr_sha"] = compute_base_manifest_sha256(bpath)
        cache["shard_map_cache"] = _scan_checkpoint_shard_keys(bpath)
        cache["hash_cache"] = {}
        cache["layer_wfp_cache"] = {}

    expected_fp = str(cache["base_hdr_sha"])[:16]
    shard_map_cache = cache["shard_map_cache"]
    hash_cache = cache["hash_cache"]
    layer_wfp_cache = cache["layer_wfp_cache"]

    for name, meta in layer_metas:
        shard_fp = str(meta.get("model_fingerprint") or "").strip()
        if not shard_fp:
            raise ValueError(
                f"Cannot certify {name!r} against --base-dir {base_dir!r}: shard metadata is missing model_fingerprint"
            )
        if shard_fp != expected_fp:
            raise ValueError(
                f"Base checkpoint identity mismatch for {bpath} on {name}: shard records "
                f"model_fingerprint={shard_fp!r}, but supplied base checkpoint has {expected_fp!r}"
            )
        raw_lid = meta.get("layer_idx")
        if raw_lid is None or not str(raw_lid).strip().isdigit():
            raise ValueError(
                f"Cannot certify {name!r} against --base-dir {base_dir!r}: shard metadata lacks valid integer layer_idx"
            )
        lid = int(str(raw_lid).strip())
        recorded_wfp = str(meta.get("weight_content_fp") or "").strip()
        if not recorded_wfp or not _WFP_STRICT_RX.fullmatch(recorded_wfp):
            raise ValueError(
                f"Cannot certify {name!r} against --base-dir {base_dir!r}: invalid/missing "
                f"weight_content_fp={meta.get('weight_content_fp')!r}"
            )
        if lid not in layer_wfp_cache:
            layer_wfp_cache[lid] = layer_weight_content_fingerprint(
                bpath, lid, hash_cache=hash_cache, shard_map_cache=shard_map_cache
            )
        expected_wfp = layer_wfp_cache[lid]
        if recorded_wfp != expected_wfp:
            raise ValueError(
                f"Base checkpoint weight content mismatch for {bpath} on {name}: shard records "
                f"weight_content_fp={recorded_wfp!r}, but supplied base checkpoint has {expected_wfp!r}"
            )


def _resolve_required_overlay_base_sha(
    recipe: dict[str, Any],
    *,
    base_dir: str | pathlib.Path | None = None,
    base_manifest_sha256: str | None = None,
) -> str:
    """Resolve and validate the 64-hex `base_manifest_sha256`, rejecting missing or conflicting digests."""
    override_sha: str | None = None
    if base_manifest_sha256 is not None:
        cand = str(base_manifest_sha256).strip().lower()
        if not _HEX64_RX.fullmatch(cand):
            raise ValueError(f"Invalid base_manifest_sha256={base_manifest_sha256!r} (expected 64-char hex)")
        override_sha = cand
    if base_dir is not None:
        dir_sha = _compute_validated_base_dir_sha(base_dir)
        if override_sha is not None and override_sha != dir_sha:
            raise ValueError(f"Conflicting base_manifest_sha256 ({override_sha}) vs --base-dir ({dir_sha})")
        override_sha = dir_sha
    rec_raw = recipe.get("base_manifest_sha256")
    rec_sha = str(rec_raw).strip().lower() if rec_raw else None
    if rec_sha is not None and not _HEX64_RX.fullmatch(rec_sha):
        raise ValueError(f"Invalid recipe base_manifest_sha256={rec_raw!r}")
    if override_sha is not None and rec_sha is not None and override_sha != rec_sha:
        raise ValueError(f"Conflicting base_manifest_sha256 override ({override_sha}) != recipe ({rec_sha})")
    eff = override_sha or rec_sha
    if not eff:
        raise ValueError(
            "Overlay finalization/publishing requires a valid 64-hex base_manifest_sha256 "
            "(complete-mode sources cannot supply an overlay base digest; pass --base-dir / "
            "base_manifest_sha256 or use overlay sources)."
        )
    return eff


def _lookup_hf_sibling_meta(
    api: Any,
    repo_id: str,
    revision: str,
    cache: dict[tuple[str, str], dict[str, tuple[int, str | None]] | None],
) -> dict[str, tuple[int, str | None]] | None:
    key = (repo_id, revision)
    if key in cache:
        return cache[key]
    if api is None or not hasattr(api, "repo_info"):
        cache[key] = None
        return None
    info = api.repo_info(repo_id=repo_id, revision=revision, repo_type="model", files_metadata=True)
    raw_sibs = getattr(info, "siblings", None)
    if raw_sibs is None:
        cache[key] = None
        return None
    out: dict[str, tuple[int, str | None]] = {}
    for s in raw_sibs:
        sz = int(getattr(s, "size", 0) or 0)
        lfs = getattr(s, "lfs", None)
        lsha = lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)
        norm_sha = str(lsha).lower() if isinstance(lsha, str) and _HEX64_RX.fullmatch(lsha.lower()) else None
        out[str(s.rfilename)] = (sz, norm_sha)
    cache[key] = out
    return out


def _verify_remote_shard_pin(
    source: dict[str, Any],
    lkey: str,
    src: _RangeShardSource,
    *,
    api: Any | None = None,
    repo_info_cache: dict[tuple[str, str], dict[str, tuple[int, str | None]] | None] | None = None,
    hf_token: str | None = None,
    url_resolver: Callable[[str, str, str], str] | None = None,
    require_sha: bool = False,
    precomputed_sha: str | None = None,
    allow_inline_full_download: bool = True,
) -> str | None:
    """Verify remote shard exact size & SHA-256 against pinned Hub metadata or bounded buffered full-stream hash."""
    if str(source.get("source_kind")) != "hf":
        return None
    sinfo = source["shards"][lkey]
    fn = str(sinfo["filename"])
    exp_sz = int(sinfo["size_bytes"])
    declared = str(sinfo["sha256"]).lower() if sinfo.get("sha256") else None
    repo_id = str(source["repo_id"])
    revision = str(source["revision"])

    if src.remote_total_bytes is not None and src.remote_total_bytes != exp_sz:
        raise ValueError(
            f"Layer {lkey}: remote shard {fn} actual HTTP size {src.remote_total_bytes} != declared {exp_sz}"
        )

    eff_api = api
    if eff_api is None and url_resolver is None and (declared is not None or require_sha):
        try:
            from huggingface_hub import HfApi

            eff_api = HfApi(token=hf_token)
        except Exception:
            eff_api = None

    cache = repo_info_cache if repo_info_cache is not None else {}
    sibs = _lookup_hf_sibling_meta(eff_api, repo_id, revision, cache) if eff_api is not None else None
    if sibs is not None:
        if fn not in sibs:
            raise FileNotFoundError(f"Remote shard {fn!r} missing from {repo_id}@{revision}")
        hub_sz, hub_sha = sibs[fn]
        if hub_sz > 0 and hub_sz != exp_sz:
            raise ValueError(
                f"Layer {lkey}: remote shard {repo_id}@{revision}:{fn} size {hub_sz} != declared {exp_sz}"
            )
        if declared is not None and hub_sha is not None and hub_sha != declared:
            raise ValueError(
                f"Layer {lkey}: remote shard {repo_id}@{revision}:{fn} Hub LFS SHA-256 "
                f"{hub_sha} != declared {declared}"
            )
        if hub_sha is not None:
            if precomputed_sha is not None and precomputed_sha != hub_sha:
                raise ValueError(
                    f"Layer {lkey}: remote shard {repo_id}@{revision}:{fn} downloaded SHA-256 "
                    f"{precomputed_sha} != Hub LFS {hub_sha}"
                )
            return hub_sha

    if precomputed_sha is not None:
        if declared is not None and precomputed_sha != declared:
            raise ValueError(
                f"Layer {lkey}: remote shard {fn} SHA-256 mismatch (actual={precomputed_sha} != declared={declared})"
            )
        return precomputed_sha

    if declared is None and not require_sha:
        return None

    if allow_inline_full_download and exp_sz <= _MAX_INLINE_REMOTE_HASH_BYTES:
        buf = bytearray()
        h = hashlib.sha256()
        off = 0
        while off < exp_sz:
            n = min(1 << 20, exp_sz - off)
            chunk = src.read_range(off, n)
            buf.extend(chunk)
            h.update(chunk)
            off += n
        if src.remote_total_bytes is not None and src.remote_total_bytes != exp_sz:
            raise ValueError(
                f"Layer {lkey}: remote shard {fn} actual HTTP size {src.remote_total_bytes} != declared {exp_sz}"
            )
        actual = h.hexdigest()
        if declared is not None and actual != declared:
            raise ValueError(
                f"Layer {lkey}: remote shard {fn} SHA-256 mismatch (actual={actual} != declared={declared})"
            )
        src.set_verified_buffer(bytes(buf))
        return actual

    raise ValueError(
        f"Layer {lkey}: cannot verify remote SHA-256 for {repo_id}@{revision}:{fn} "
        "(missing Hub LFS metadata and shard exceeds inline verification limit)"
    )
