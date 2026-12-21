# SPDX-License-Identifier: Apache-2.0
"""Decentralized Hugging Face Hub search for UTQ Indexes and source checkpoints (zero hardcoded usernames)."""
from __future__ import annotations

import inspect
from typing import Any


def _extract_tag_value(tags: list[str], prefix: str) -> str | None:
    pfx = f"{prefix}:"
    for t in tags:
        if isinstance(t, str) and t.startswith(pfx):
            val = t[len(pfx) :].strip()
            if val:
                return val
    return None


def _entry_from_model_info(info: Any) -> dict[str, Any]:
    repo_id = str(getattr(info, "id", "") or getattr(info, "modelId", "") or "")
    author = repo_id.split("/", 1)[0] if "/" in repo_id else str(getattr(info, "author", "") or "unknown")
    raw_tags = list(getattr(info, "tags", None) or [])
    tags = [str(t) for t in raw_tags]
    is_index = ("utq_index" in tags) or repo_id.lower().endswith("-utq-index")
    compat_id = _extract_tag_value(tags, "utq_compat_id")
    base_model = _extract_tag_value(tags, "base_model")
    bpw_tag = _extract_tag_value(tags, "utq_bpw")
    downloads = int(getattr(info, "downloads", 0) or 0)
    likes = int(getattr(info, "likes", 0) or 0)
    sha = str(getattr(info, "sha", "") or "")
    last_mod = str(getattr(info, "lastModified", "") or getattr(info, "last_modified", "") or "")
    return {
        "repo_id": repo_id,
        "author": author,
        "kind": "index" if is_index else "source",
        "base_model": base_model,
        "compat_id": compat_id,
        "bpw_tag": bpw_tag,
        "downloads": downloads,
        "likes": likes,
        "sha": sha,
        "last_modified": last_mod,
        "tags": tags,
    }


def search_utq_models(
    base_model: str | None = None,
    *,
    author: str | None = None,
    compat_id: str | None = None,
    limit: int = 50,
    hf_token: str | bool | None = None,
    _api: Any | None = None,
) -> dict[str, Any]:
    """Read-only decentralized search for UTQ Indexes and source checkpoints on Hugging Face Hub.

    Never hardcodes any username or organization; groups results strictly by author and ranks by
    `(downloads, likes)` descending so users explicitly choose which publisher to trust.
    """
    if _api is None:
        from huggingface_hub import HfApi

        api = HfApi(token=hf_token)
    else:
        api = _api

    tag_filters: list[str] = ["utq"]
    if base_model and base_model.strip():
        tag_filters.append(f"base_model:{base_model.strip()}")
    if compat_id and compat_id.strip():
        tag_filters.append(f"utq_compat_id:{compat_id.strip()}")

    kwargs: dict[str, Any] = {
        "filter": tag_filters,
        "sort": "downloads",
        "limit": max(1, int(limit)),
        "full": True,
    }
    try:
        sig = inspect.signature(api.list_models)
        if "direction" in sig.parameters:
            kwargs["direction"] = -1
    except (TypeError, ValueError):
        pass
    if author and author.strip():
        kwargs["author"] = author.strip()

    raw_models = list(api.list_models(**kwargs))
    entries = [_entry_from_model_info(m) for m in raw_models if getattr(m, "id", None) or getattr(m, "modelId", None)]

    # Post-filter defensively (exact base_model match; avoid loose substring collisions)
    if base_model and base_model.strip():
        bm_low = base_model.strip().lower()
        bm_leaf = bm_low.rsplit("/", 1)[-1]
        entries = [
            e
            for e in entries
            if (e["base_model"] and e["base_model"].lower() == bm_low)
            or (not e["base_model"] and e["repo_id"].rsplit("/", 1)[-1].lower().startswith(f"{bm_leaf}-utq"))
        ]
    if compat_id and compat_id.strip():
        cid_low = compat_id.strip().lower()
        entries = [e for e in entries if e["compat_id"] and e["compat_id"].lower() == cid_low]
    if author and author.strip():
        a_low = author.strip().lower()
        entries = [e for e in entries if e["author"].lower() == a_low]

    by_author: dict[str, dict[str, Any]] = {}
    for e in entries:
        a = e["author"]
        grp = by_author.setdefault(
            a,
            {
                "author": a,
                "total_downloads": 0,
                "total_likes": 0,
                "indexes": [],
                "sources": [],
            },
        )
        grp["total_downloads"] += e["downloads"]
        grp["total_likes"] += e["likes"]
        if e["kind"] == "index":
            grp["indexes"].append(e)
        else:
            grp["sources"].append(e)

    authors_ranked = sorted(
        by_author.values(),
        key=lambda g: (-int(g["total_downloads"]), -int(g["total_likes"]), str(g["author"])),
    )
    for grp in authors_ranked:
        grp["indexes"].sort(key=lambda e: (-e["downloads"], -e["likes"], e["repo_id"]))
        grp["sources"].sort(key=lambda e: (-e["downloads"], -e["likes"], e["repo_id"]))

    return {
        "ok": True,
        "query": {
            "base_model": base_model,
            "author": author,
            "compat_id": compat_id,
            "limit": int(limit),
        },
        "total_repos": len(entries),
        "authors": authors_ranked,
    }


def format_search_table(result: dict[str, Any]) -> str:
    """Render a compact human-readable table grouped by author."""
    authors = result.get("authors") or []
    if not authors:
        return "No UTQ Indexes or source checkpoints matched your query on Hugging Face Hub."
    lines: list[str] = [f"Found {result['total_repos']} UTQ repos across {len(authors)} author(s):"]
    for grp in authors:
        lines.append(
            f"\n[{grp['author']}] downloads={grp['total_downloads']:,} likes={grp['total_likes']:,}"
        )
        for b in grp["indexes"]:
            cid = f" compat_prefix={b['compat_id'][:12]}..." if b.get("compat_id") else ""
            lines.append(
                f"  INDEX  {b['repo_id']} (dl={b['downloads']:,}, likes={b['likes']}{cid})\n"
                f"        -> utq plan --index {b['repo_id']} --target-gib <GiB>"
            )
        for d in grp["sources"]:
            rt = f" bpw={d['bpw_tag']}" if d.get("bpw_tag") else ""
            lines.append(f"  SOURCE {d['repo_id']} (dl={d['downloads']:,}, likes={d['likes']}{rt})")
    return "\n".join(lines)
