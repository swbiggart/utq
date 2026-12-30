# SPDX-License-Identifier: Apache-2.0
"""UTQ Index builder and strict verifier (`utq.index.v1`) with pinned SHAs and compat_fingerprint."""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
from typing import Any, Callable

from .._core.compat import (
    check_sources_compatible, compute_dir_compat_fingerprint, extract_moe_shard_geometry,
    shard_compat_fingerprint, shard_compat_fingerprint_from_header, verify_remote_source_geometry_and_stats,
)
from .._core.enc_common import hash_file
from .._core.paths import read_safetensors_header, write_json_atomic
from ..pack import (
    UTQ_INDEX_SCHEMA, UTQ_CROSS_SHARD_ALL_KEYS, canonical_json_sha256,
    check_cross_shard_metadata_consistency, is_pinned_commit_sha, validate_safe_shard_filename,
)
from ._rate_compat import (
    validate_index_doc_compat as validate_index_doc, validate_stats_doc_compat as validate_stats_doc,
    verify_shard_compat as verify_utq_safetensors, verify_shard_header_compat as verify_utq_safetensors_header,
)
from ._expert_hashes import build_expert_hash_sidecar
from ._helpers import (
    _HEX64_RX, _check_shard_gu_signs_shared, _compute_validated_base_dir_sha, _list_utq_candidate_shards,
    _resolve_auth_token, _verify_base_dir_identity, _verify_declared_wfp,
    _verify_remote_shard_pin, _verify_shard_tensor_layer_binding,
)
from .range_io import _open_source_shard

_LAYER_SHARD_RX = re.compile(r"L(\d+)\.safetensors$", re.IGNORECASE)


def _inspect_local_source(source_dir: pathlib.Path) -> dict[str, Any]:
    shard_headers: list[tuple[str, dict[str, Any]]] = []
    rate_set: set[int] = set()
    cb_set: set[int] = set()
    shard_metas: list[tuple[str, dict[str, Any]]] = []
    shard_map: dict[str, dict[str, Any]] = {}
    base_model: str | None = None
    base_manifest_sha: str | None = None
    base_revision: str | None = None
    cfg_compat_fp: str | None = None
    cfg: dict[str, Any] | None = None

    cfg_p = source_dir / "utq_config.json"
    if cfg_p.is_file():
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        base_model = cfg.get("base_model") or cfg.get("base_model_id")
        if cfg.get("packaging_mode") == "overlay":
            base_manifest_sha = cfg.get("base_manifest_sha256")
        base_revision = cfg.get("base_revision")
        if isinstance(cfg.get("compat_fingerprint"), str) and cfg["compat_fingerprint"].strip():
            cfg_compat_fp = cfg["compat_fingerprint"].strip().lower()

    shards = _list_utq_candidate_shards(source_dir, cfg)
    if not shards:
        raise FileNotFoundError(f"No .safetensors shards found in local source {source_dir}")

    for sp in shards:
        verify_utq_safetensors(sp, strict_utq=True, strict_align=False)
        hdr, _, _ = read_safetensors_header(sp)
        meta = hdr.get("__metadata__", {})
        cb_map = json.loads(meta.get("codebook_map_json", "{}"))
        rate_map = json.loads(meta.get("bpw_x2_map_json", "{}"))
        moe_keys = [k for k, v in hdr.items() if k != "__metadata__" and k.endswith(".trellis") and len(v.get("shape", [])) == 4]
        if not moe_keys:
            continue
        shard_headers.append((sp.name, hdr))
        shard_metas.append((sp.name, dict(meta)))
        for k in moe_keys:
            pfx = k.removesuffix(".trellis")
            nw = int(hdr[k]["shape"][3])
            rate_set.add(int(rate_map.get(pfx, nw // 4)))
            cb_set.add(int(cb_map.get(pfx, meta.get("codebook_id", 0))))
        m = _LAYER_SHARD_RX.search(sp.name)
        lkey = str(int(m.group(1))) if m is not None else sp.stem
        proj_roles, num_experts = extract_moe_shard_geometry(hdr, ctx=str(sp))
        h_sha = hashlib.sha256()
        hash_file(h_sha, sp)
        s_entry: dict[str, Any] = {
            "filename": validate_safe_shard_filename(sp.name, str(sp)),
            "size_bytes": sp.stat().st_size,
            "sha256": h_sha.hexdigest(),
            "gu_signs_shared": _check_shard_gu_signs_shared(hdr),
        }
        if proj_roles:
            s_entry["projection_roles"] = list(proj_roles)
        if num_experts > 0:
            s_entry["num_experts"] = int(num_experts)
        for mk in ("weight_content_fp", "encoder_tag", "hessian_fingerprint"):
            mv = str(meta.get(mk) or "").strip()
            if mv:
                s_entry[mk] = mv
        shard_map[lkey] = s_entry

    if not shard_map:
        raise ValueError(f"Source checkpoint {source_dir} contains zero MoE layer shards")
    canonical_compat_fp = compute_dir_compat_fingerprint(shard_headers, ctx=str(source_dir))
    if not canonical_compat_fp:
        raise ValueError(
            f"Source checkpoint {source_dir} lacks required shard provenance ('model_fingerprint'/'seed') "
            "for compat_fingerprint"
        )
    if cfg_compat_fp is not None and cfg_compat_fp != canonical_compat_fp:
        raise ValueError(
            f"Source checkpoint {source_dir}: utq_config.json compat_fingerprint={cfg_compat_fp!r} "
            f"disagrees with canonical shard digest {canonical_compat_fp!r}"
        )
    meta_errs = check_cross_shard_metadata_consistency(shard_metas, UTQ_CROSS_SHARD_ALL_KEYS)
    if meta_errs:
        raise ValueError(f"Source checkpoint {source_dir} has inconsistent shard metadata: {'; '.join(meta_errs)}")
    if len(rate_set) != 1 or len(cb_set) != 1:
        raise ValueError(
            f"Source checkpoint {source_dir} must be a single uniform (bpw_x2, codebook_id) tier, "
            f"got rates={sorted(rate_set)}, cbs={sorted(cb_set)}"
        )

    enc_meta = {
        k: str(shard_metas[0][1][k]).strip()
        for k in UTQ_CROSS_SHARD_ALL_KEYS
        if k in shard_metas[0][1] and str(shard_metas[0][1][k]).strip()
    }
    stats_doc: dict[str, Any] | None = None
    stats_p = source_dir / "utq_stats.json"
    if stats_p.is_file():
        stats_doc = validate_stats_doc(json.loads(stats_p.read_text(encoding="utf-8")))
        if stats_doc["compat_fingerprint"] != canonical_compat_fp:
            raise ValueError(f"{stats_p}: compat_fingerprint disagrees with shards in {source_dir}")

    return {
        "source_kind": "local",
        "local_dir": str(source_dir),
        "author": "local",
        "bpw_x2": next(iter(rate_set)),
        "codebook_id": next(iter(cb_set)),
        "compat_fingerprint": canonical_compat_fp,
        "encoder_metadata": enc_meta,
        "base_model": base_model,
        "base_manifest_sha256": base_manifest_sha,
        "base_revision": base_revision,
        "shards": shard_map,
        "shard_metas": shard_metas,
        "stats_embedded": stats_doc,
    }


def _inspect_hf_source(repo_spec: str, *, hf_token: str | bool | None = None) -> dict[str, Any]:
    from huggingface_hub import HfApi, hf_hub_download

    if "@" in repo_spec:
        repo_id, raw_rev = repo_spec.split("@", 1)
    else:
        repo_id, raw_rev = repo_spec, None
    repo_id = repo_id.strip()
    if "/" not in repo_id:
        raise ValueError(f"Invalid HF source repo spec {repo_spec!r}; expected 'owner/repo[@rev]'")
    author = repo_id.split("/", 1)[0]

    api = HfApi(token=hf_token)
    info = api.repo_info(repo_id=repo_id, revision=raw_rev, repo_type="model", files_metadata=True)
    pinned_sha = str(getattr(info, "sha", "") or "")
    if not is_pinned_commit_sha(pinned_sha):
        raise ValueError(f"HF repo {repo_id!r} did not resolve to a pinned 40-char commit SHA (got {pinned_sha!r})")

    siblings: dict[str, int] = {}
    sibling_shas: dict[str, str] = {}
    for s in getattr(info, "siblings", None) or []:
        siblings[s.rfilename] = int(getattr(s, "size", 0) or 0)
        lfs = getattr(s, "lfs", None)
        lsha = lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)
        if isinstance(lsha, str) and len(lsha) == 64:
            sibling_shas[s.rfilename] = lsha.lower()
    if "utq_config.json" not in siblings:
        raise FileNotFoundError(f"HF source {repo_id}@{pinned_sha} is missing utq_config.json")

    cfg_local = pathlib.Path(
        hf_hub_download(repo_id=repo_id, filename="utq_config.json", revision=pinned_sha, token=hf_token)
    )
    cfg = json.loads(cfg_local.read_text(encoding="utf-8"))
    cfg_shas = cfg.get("shard_sha256") if isinstance(cfg.get("shard_sha256"), dict) else {}
    tensors = cfg.get("tensors") or {}
    rate_set = {int(t["bpw_x2"]) for t in tensors.values() if t.get("kind") == "moe" and t.get("bpw_x2") is not None}
    cb_set = {
        int(t["codebook_id"]) for t in tensors.values() if t.get("kind") == "moe" and t.get("codebook_id") is not None
    }
    if len(rate_set) != 1 or len(cb_set) != 1:
        raise ValueError(
            f"HF source {repo_id}@{pinned_sha} must have one uniform MoE (bpw_x2, cb_id), "
            f"got rates={sorted(rate_set)}, cbs={sorted(cb_set)}"
        )

    shard_map: dict[str, dict[str, Any]] = {}
    for fname, sz in sorted(siblings.items()):
        if not fname.endswith(".safetensors") or "passthrough" in fname:
            continue
        m = _LAYER_SHARD_RX.search(fname)
        if m is not None:
            s_entry: dict[str, Any] = {"filename": fname, "size_bytes": sz}
            sha_val = sibling_shas.get(fname) or (
                str(cfg_shas[fname]).lower() if isinstance(cfg_shas.get(fname), str) else None
            )
            if sha_val and len(sha_val) == 64:
                s_entry["sha256"] = sha_val
            shard_map[str(int(m.group(1)))] = s_entry

    stats_doc: dict[str, Any] | None = None
    cfg_compat_fp = cfg.get("compat_fingerprint")
    compat_fp = cfg_compat_fp
    if "utq_stats.json" in siblings:
        st_local = pathlib.Path(
            hf_hub_download(repo_id=repo_id, filename="utq_stats.json", revision=pinned_sha, token=hf_token)
        )
        stats_doc = validate_stats_doc(json.loads(st_local.read_text(encoding="utf-8")))
        stats_compat_fp = stats_doc["compat_fingerprint"]
        if cfg_compat_fp and str(cfg_compat_fp).strip() != str(stats_compat_fp).strip():
            raise ValueError(
                f"HF source {repo_id}@{pinned_sha}: utq_config.json compat_fingerprint={cfg_compat_fp!r} "
                f"disagrees with utq_stats.json compat_fingerprint={stats_compat_fp!r}"
            )
        compat_fp = stats_compat_fp

    if not compat_fp:
        raise ValueError(
            f"HF source {repo_id}@{pinned_sha} lacks compat_fingerprint in utq_config.json or utq_stats.json; "
            "run `utq index stats` first or provide a local source directory."
        )

    raw_enc_meta = cfg.get("encoder_metadata") if isinstance(cfg.get("encoder_metadata"), dict) else {}
    enc_meta = {
        k: str(raw_enc_meta.get(k) if raw_enc_meta.get(k) is not None else cfg.get(k)).strip()
        for k in UTQ_CROSS_SHARD_ALL_KEYS
        if (raw_enc_meta.get(k) is not None and str(raw_enc_meta.get(k)).strip())
        or (cfg.get(k) is not None and str(cfg.get(k)).strip())
    }
    return {
        "source_kind": "hf",
        "repo_id": repo_id,
        "revision": pinned_sha,
        "author": author,
        "bpw_x2": next(iter(rate_set)),
        "codebook_id": next(iter(cb_set)),
        "compat_fingerprint": str(compat_fp),
        "encoder_metadata": enc_meta,
        "base_model": cfg.get("base_model") or cfg.get("base_model_id"),
        "base_manifest_sha256": cfg.get("base_manifest_sha256") if cfg.get("packaging_mode") == "overlay" else None,
        "base_revision": cfg.get("base_revision"),
        "shards": shard_map,
        "shard_metas": None,
        "stats_embedded": stats_doc,
    }


def _populate_hf_source_shard_metas(
    source: dict[str, Any],
    *,
    tok: str | None,
    url_resolver: Callable[[str, str, str], str] | None,
    repo_info_cache: dict[tuple[str, str], dict[str, tuple[int, str | None]] | None],
) -> None:
    if source.get("source_kind") != "hf" or source.get("shard_metas"):
        return
    d_metas: list[tuple[str, dict[str, Any]]] = []
    for lkey, sinfo in sorted((source.get("shards") or {}).items()):
        fn = str(sinfo["filename"])
        lbl = f"{source['repo_id']}:{fn}"
        src = _open_source_shard(source, fn, hf_token=tok, url_resolver=url_resolver)
        dhdr, dstart = src.header()
        verify_utq_safetensors_header(
            dhdr, dstart, int(sinfo["size_bytes"]), name=lbl, strict_utq=True, strict_align=False
        )
        _verify_remote_shard_pin(
            source, lkey, src, repo_info_cache=repo_info_cache, hf_token=tok, url_resolver=url_resolver
        )
        meta = dict(dhdr.get("__metadata__", {}) or {})
        _verify_shard_tensor_layer_binding(dhdr, lkey, meta, lbl)
        actual_fp = shard_compat_fingerprint_from_header(dhdr, ctx=lbl)
        expected_fp = str(source.get("compat_fingerprint") or "").strip().lower()
        if expected_fp and actual_fp != expected_fp:
            raise ValueError(
                f"{lbl}: remote shard compat_fingerprint={actual_fp!r} disagrees with manifest {expected_fp!r}"
            )
        check_sources_compatible([(lbl, meta)], require_weight_fp=True, require_same_layer=True)
        _verify_declared_wfp(sinfo, meta, lbl)
        proj_roles, num_experts = extract_moe_shard_geometry(dhdr, ctx=lbl)
        sinfo["projection_roles"] = list(proj_roles)
        sinfo["gu_signs_shared"] = _check_shard_gu_signs_shared(dhdr)
        if num_experts > 0:
            sinfo["num_experts"] = int(num_experts)
        else:
            sinfo.pop("num_experts", None)
        for mk in ("weight_content_fp", "encoder_tag", "hessian_fingerprint"):
            mv = str(meta.get(mk) or "").strip()
            if mv:
                sinfo[mk] = mv
        d_metas.append((lbl, meta))
    source["shard_metas"] = d_metas


def build_utq_index(
    source_specs: list[str | pathlib.Path],
    *,
    out_path: str | pathlib.Path,
    expert_hashes_out: str | pathlib.Path | None = None,
    base_model: str | None = None,
    base_dir: str | pathlib.Path | None = None,
    base_manifest_sha256: str | None = None,
    author: str | None = None,
    base_components: dict[str, Any] | None = None,
    domain_profiles: dict[str, Any] | None = None,
    allow_cross_author: bool = False,
    hf_token: str | bool | None = None,
    url_resolver: Callable[[str, str, str], str] | None = None,
) -> dict[str, Any]:
    """Build and strictly validate a versioned `utq_index.json` (`utq.index.v1`) from local or HF source checkpoints."""
    if not source_specs:
        raise ValueError("build_utq_index requires at least one source spec")
    eff_base_dir = pathlib.Path(base_dir).expanduser() if base_dir is not None else None

    inspected: list[dict[str, Any]] = []
    for raw in source_specs:
        p = pathlib.Path(str(raw)).expanduser()
        if p.is_dir():
            inspected.append(_inspect_local_source(p.resolve()))
        elif expert_hashes_out is not None:
            raise ValueError("--expert-hashes-out requires local sources")
        else:
            inspected.append(_inspect_hf_source(str(raw), hf_token=hf_token))

    fps = {d["compat_fingerprint"] for d in inspected}
    if len(fps) != 1:
        raise ValueError(
            f"Refusing to build UTQ Index with mismatched compat_fingerprint across sources: {sorted(fps)}"
        )
    source_meta_pairs = [
        (d.get("repo_id") or d.get("local_dir") or f"source_{i}", d.get("encoder_metadata") or {})
        for i, d in enumerate(inspected)
    ]
    meta_errs = check_cross_shard_metadata_consistency(source_meta_pairs, UTQ_CROSS_SHARD_ALL_KEYS)
    if meta_errs:
        raise ValueError(
            "Refusing to build UTQ Index with incompatible source metadata:\n  - " + "\n  - ".join(meta_errs)
        )
    layer_sets = [set(d["shards"].keys()) for d in inspected]
    if any(ls != layer_sets[0] for ls in layer_sets[1:]):
        raise ValueError("Refusing to build UTQ Index with mismatched layer sets across sources")

    tok = _resolve_auth_token(hf_token)
    repo_info_cache: dict[tuple[str, str], dict[str, tuple[int, str | None]] | None] = {}
    if any(d.get("source_kind") == "hf" for d in inspected):
        for d in inspected:
            _populate_hf_source_shard_metas(d, tok=tok, url_resolver=url_resolver, repo_info_cache=repo_info_cache)

    for d in inspected:
        st_emb = d.get("stats_embedded")
        if st_emb is None:
            continue
        st_layers = st_emb.get("layers") or {}
        for lkey, sinfo in sorted((d.get("shards") or {}).items()):
            l_st = st_layers.get(lkey)
            if not isinstance(l_st, dict) or not isinstance(l_st.get("projections"), dict):
                raise ValueError(f"Source utq_stats.json missing layer {lkey!r} stats")
            projs = l_st["projections"]
            exp_roles = sinfo.get("projection_roles")
            exp_ne = sinfo.get("num_experts")
            if exp_roles and sorted(projs.keys()) != sorted(exp_roles):
                raise ValueError(
                    f"Layer {lkey}: utq_stats.json projections {sorted(projs.keys())} != shard {sorted(exp_roles)}"
                )
            if exp_ne and any(int(pi.get("num_experts", 0)) != int(exp_ne) for pi in projs.values()):
                raise ValueError(f"Layer {lkey}: utq_stats.json num_experts disagrees with shard num_experts={exp_ne}")

    for lkey in sorted(layer_sets[0]):
        wfps = [str(d["shards"][lkey].get("weight_content_fp") or "") for d in inspected]
        non_empty = [w for w in wfps if w]
        if non_empty and (len(non_empty) != len(wfps) or len(set(non_empty)) != 1):
            raise ValueError(f"Layer {lkey}: mismatched weight_content_fp across sources ({wfps})")
    authors = {
        (d["repo_id"].split("/", 1)[0] if d["source_kind"] == "hf" else str(d.get("author") or "local"))
        for d in inspected
    }
    if len(authors) > 1 and not allow_cross_author:
        raise ValueError(
            f"Refusing to mix source checkpoints across multiple authors ({sorted(authors)}) without allow_cross_author=True"
        )

    eff_base = base_model or next((d["base_model"] for d in inspected if d.get("base_model")), None) or "unknown"
    eff_author = author or (next(iter(authors)) if len(authors) == 1 else "multi-author")

    # Sort sources deterministically by (bpw_x2, codebook_id)
    inspected.sort(key=lambda d: (int(d["bpw_x2"]), int(d["codebook_id"])))
    sources_clean: list[dict[str, Any]] = []
    stats_by_source: dict[str, dict[str, Any]] = {}
    metric_sources_seen: set[str] = set()
    for d in inspected:
        dkey = f"r{d['bpw_x2']}_cb{d['codebook_id']}"
        entry: dict[str, Any] = {
            "key": dkey,
            "source_kind": d["source_kind"],
            "author": d["author"],
            "bpw_x2": d["bpw_x2"],
            "codebook_id": d["codebook_id"],
            "shards": d["shards"],
        }
        if d["source_kind"] == "hf":
            entry["repo_id"] = d["repo_id"]
            entry["revision"] = d["revision"]
        else:
            entry["local_dir"] = d["local_dir"]
        if d.get("stats_embedded") is not None:
            msrc = str(d["stats_embedded"]["metric_source"])
            stats_by_source[dkey] = d["stats_embedded"]["layers"]
            entry["has_stats"] = True
            entry["metric_source"] = msrc
            metric_sources_seen.add(msrc)
        else:
            entry["has_stats"] = False
        sources_clean.append(entry)
    if len(metric_sources_seen) > 1:
        raise ValueError(
            "Refusing to combine incompatible utq_stats metric_source families across sources: "
            f"{sorted(metric_sources_seen)}"
        )

    base_mshas: set[str] = set()
    for d in inspected:
        raw_bm = d.get("base_manifest_sha256")
        if raw_bm:
            norm_bm = str(raw_bm).strip().lower()
            if not _HEX64_RX.fullmatch(norm_bm):
                raise ValueError(f"Invalid source base_manifest_sha256={raw_bm!r} (expected 64-char hex)")
            base_mshas.add(norm_bm)
    if len(base_mshas) > 1:
        raise ValueError(f"Mismatched base_manifest_sha256 across sources: {sorted(base_mshas)}")
    override_sha: str | None = None
    if base_manifest_sha256 is not None:
        cand_sha = str(base_manifest_sha256).strip().lower()
        if not _HEX64_RX.fullmatch(cand_sha):
            raise ValueError(f"Invalid base_manifest_sha256={base_manifest_sha256!r} (expected 64-char hex)")
        override_sha = cand_sha
    if eff_base_dir is not None:
        dir_sha = _compute_validated_base_dir_sha(eff_base_dir)
        if override_sha is not None and override_sha != dir_sha:
            raise ValueError(f"Conflicting base_manifest_sha256 ({override_sha}) vs --base-dir ({dir_sha})")
        override_sha = dir_sha
    if override_sha is not None:
        if base_mshas and next(iter(base_mshas)) != override_sha:
            raise ValueError(
                f"Conflicting base_manifest_sha256 override ({override_sha}) != source digest ({next(iter(base_mshas))})"
            )
        base_mshas = {override_sha}
    if eff_base_dir is not None:
        base_cache: dict[str, Any] = {}
        for d in inspected:
            _verify_base_dir_identity(eff_base_dir, d.get("shard_metas") or [], base_cache=base_cache)
    base_revs = {str(d["base_revision"]) for d in inspected if d.get("base_revision")}

    doc: dict[str, Any] = {
        "schema_version": UTQ_INDEX_SCHEMA,
        "base_model": str(eff_base),
        "compat_fingerprint": next(iter(fps)),
        "author": str(eff_author),
        "cross_author": len(authors) > 1,
        "sources": sources_clean,
        **({"required_features": ["rate_high"]} if any(s["bpw_x2"] >= 13 for s in sources_clean) else {}),
    }
    if base_mshas:
        doc["base_manifest_sha256"] = next(iter(base_mshas))
    if len(base_revs) == 1:
        doc["base_revision"] = next(iter(base_revs))
    if stats_by_source:
        doc["source_stats"] = stats_by_source
        if len(metric_sources_seen) == 1:
            doc["stats_metric_source"] = next(iter(metric_sources_seen))
    if base_components:
        doc["base_components"] = base_components
    if domain_profiles:
        doc["domain_profiles"] = domain_profiles

    validate_index_doc(doc)
    if expert_hashes_out is not None:
        doc["expert_hashes_sha256"] = build_expert_hash_sidecar(sources_clean, expert_hashes_out, index_path=out_path)
    doc["index_sha256"] = canonical_json_sha256(doc)
    write_json_atomic(pathlib.Path(out_path), doc)
    return doc


def verify_utq_index(
    index_path: str | pathlib.Path,
    *,
    verify_remote: bool = False,
    hf_token: str | bool | None = None,
    url_resolver: Callable[[str, str, str], str] | None = None,
) -> dict[str, Any]:
    """Strictly verify a `utq_index.json` (`utq.index.v1`) file and optionally probe source endpoints."""
    bp = pathlib.Path(index_path).expanduser()
    if not bp.is_file():
        raise FileNotFoundError(f"UTQ Index file does not exist: {bp}")
    doc = json.loads(bp.read_text(encoding="utf-8"))
    validate_index_doc(doc)

    checked_shards = 0
    revision_checked = 0
    size_checked = 0
    sha256_checked = 0
    tok = _resolve_auth_token(hf_token) if verify_remote else None
    repo_info_cache: dict[tuple[str, str], dict[str, tuple[int, str | None]] | None] = {}
    for d in doc["sources"]:
        if d["source_kind"] == "local":
            ldir = pathlib.Path(d["local_dir"])
            if not ldir.is_dir():
                raise FileNotFoundError(f"Index local source missing: {ldir}")
            for sinfo in d["shards"].values():
                sp = ldir / str(sinfo["filename"])
                if not sp.is_file():
                    raise FileNotFoundError(f"Index local shard missing: {sp}")
                if int(sp.stat().st_size) != int(sinfo["size_bytes"]):
                    raise ValueError(f"Index local shard size mismatch for {sp}")
                size_checked += 1
                if sinfo.get("sha256"):
                    h_sha = hashlib.sha256()
                    hash_file(h_sha, sp)
                    if h_sha.hexdigest() != str(sinfo["sha256"]):
                        raise ValueError(
                            f"Index local shard SHA-256 mismatch for {sp} "
                            f"(actual={h_sha.hexdigest()}, expected={sinfo['sha256']})"
                        )
                    sha256_checked += 1
                actual_fp = shard_compat_fingerprint(sp)
                if actual_fp != doc["compat_fingerprint"]:
                    raise ValueError(
                        f"Index local shard {sp} compat_fingerprint={actual_fp!r} != {doc['compat_fingerprint']!r}"
                    )
                checked_shards += 1
        elif verify_remote:
            if url_resolver is None:
                from huggingface_hub import HfApi

                api = HfApi(token=hf_token)
                info = api.repo_info(
                    repo_id=d["repo_id"], revision=d["revision"], repo_type="model", files_metadata=True
                )
                ret_sha = str(getattr(info, "sha", "") or "").strip()
                if ret_sha and ret_sha != str(d["revision"]):
                    raise ValueError(
                        f"Remote revision mismatch for {d['repo_id']}: expected {d['revision']!r}, got {ret_sha!r}"
                    )
                if ret_sha:
                    revision_checked += 1
                sibs: dict[str, tuple[int, str | None]] = {}
                for s in getattr(info, "siblings", None) or []:
                    lfs = getattr(s, "lfs", None)
                    lsha = lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)
                    sibs[s.rfilename] = (
                        int(getattr(s, "size", 0) or 0),
                        lsha.lower() if isinstance(lsha, str) and len(lsha) == 64 else None,
                    )
                repo_info_cache[(str(d["repo_id"]), str(d["revision"]))] = sibs
                for sinfo in d["shards"].values():
                    fn = str(sinfo["filename"])
                    if fn not in sibs:
                        raise FileNotFoundError(f"Remote shard {fn!r} missing from {d['repo_id']}@{d['revision']}")
                    rsz, rsha = sibs[fn]
                    if rsz != int(sinfo["size_bytes"]):
                        raise ValueError(f"Remote shard size mismatch for {d['repo_id']}@{d['revision']}:{fn}")
                    size_checked += 1
                    if sinfo.get("sha256") and rsha is not None:
                        if rsha != str(sinfo["sha256"]).lower():
                            raise ValueError(
                                f"Remote shard SHA-256 mismatch for {d['repo_id']}@{d['revision']}:{fn} "
                                f"(actual={rsha}, expected={sinfo['sha256']})"
                            )
                        sha256_checked += 1
                    checked_shards += 1
            else:
                checked_shards += len(d["shards"])
                size_checked += len(d["shards"])
                sha256_checked += sum(1 for si in d["shards"].values() if si.get("sha256"))
            probe_src = {
                **d,
                "compat_fingerprint": doc["compat_fingerprint"],
                "shards": {lk: dict(si) for lk, si in d["shards"].items()},
                "shard_metas": None,
            }
            _populate_hf_source_shard_metas(probe_src, tok=tok, url_resolver=url_resolver, repo_info_cache=repo_info_cache)
            verify_remote_source_geometry_and_stats(d, probe_src, doc.get("source_stats"))

    return {
        "ok": True,
        "schema_version": doc["schema_version"],
        "base_model": doc["base_model"],
        "compat_fingerprint": doc["compat_fingerprint"],
        "num_sources": len(doc["sources"]),
        "checked_shards": checked_shards,
        "revision_checked": revision_checked,
        "size_checked": size_checked,
        "sha256_checked": sha256_checked,
    }
