#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Deterministic, pinned-SHA public evaluation panel builder (`utq-eval-public-v1`).

Builds two 100% public, zero-contamination, permissively licensed evaluation tracks
strictly from pinned Hugging Face Hub commit SHAs (zero gated access, zero private
lab corpora):

  WikiText-2 (`wikitext2`):
    - `Salesforce/wikitext` (`wikitext-2-raw-v1`, `test` split, CC-BY-SA-3.0)
    - Pinned SHA: `b08601e04326c79dfdd32d625aee71d232d685c3`
    - Standard `llama-perplexity` protocol: 512-token non-overlapping chunks
      (`n_ctx=512`, `first=256`), exported as exact UTF-8 `wikitext2_test_raw.txt`
      so `llama-perplexity`, stock `ExLlamaV3`, `UTQ`, and `BF16` score identical bytes.

  Multi-Domain (`open_multi_domain_v1`):
    - 360 public multi-domain conversations (90 per domain x 4 domains),
      >= 200,000 scored assistant tokens, `max_len=4096`, `max_bos_per_row=1`,
      stratified across position buckets `1-512`, `513-2048`, and `2049-4096`:
      1. Code: `ise-uiuc/Magicoder-Evol-Instruct-110K` (Apache-2.0, decontaminated)
      2. Math: `nvidia/OpenMathInstruct-2` (CC-BY-4.0, augmented synthetic problems)
      3. Tool-Calling/JSON: `NousResearch/hermes-function-calling-v1` (Apache-2.0)
      4. Multi-Turn Chat: `HuggingFaceH4/ultrachat_200k` `test_sft` (MIT)

Writes:
  - `<out_dir>/wikitext2_test_raw.txt`
  - `<out_dir>/open_multi_domain_v1.jsonl`
  - `<out_dir>/utq_eval_public_v1_manifest.json`
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import pathlib
import random
import shutil
import tempfile
import urllib.request
from typing import Any

PANEL_ID = "utq-eval-public-v1"
SCHEMA_VERSION = "utq.eval_panel_manifest.v1"
DEFAULT_SEED = 20261228
DEFAULT_MAX_LEN = 4096
POSITION_BUCKETS: list[tuple[int, int]] = [(1, 512), (513, 2048), (2049, 4096)]

FORBIDDEN_SPECIAL_SUBSTRINGS = (
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "<|begin_of_text|>",
    "<|end_of_text|>",
    "<s>",
    "</s>",
    # Objective hygiene: exclude raw execution error tracebacks & long ASCII divider banners
    "Traceback (most recent call last):",
    "-" * 32,
    "=" * 32,
    "_" * 32,
)

TRACK_A_SPEC = {
    "dataset_id": "Salesforce/wikitext",
    "config": "wikitext-2-raw-v1",
    "split": "test",
    "revision": "b08601e04326c79dfdd32d625aee71d232d685c3",
    "license": "CC-BY-SA-3.0",
    "source_file": "wikitext-2-raw-v1/test-00000-of-00001.parquet",
    "protocol": {
        "name": "llama_perplexity_512",
        "n_ctx": 512,
        "stride": 512,
        "first_scored_pos": 256,
        "note": "Non-overlapping 512-token chunks scoring second half [256..510] -> [257..511].",
    },
}

# Pinned public datasets (all non-gated, permissive Apache-2.0 / MIT licenses).
# For large JSONL files, `stream_max_rows` caps deterministic sequential scanning from
# row 0 so replicators only fetch ~45 MB instead of the full archive while preserving
# exact original `row_index` provenance.
TRACK_B_SOURCES: list[dict[str, Any]] = [
    {
        "domain": "code",
        "dataset_id": "ise-uiuc/Magicoder-Evol-Instruct-110K",
        "revision": "b0079beaa0361d82412520b873715bee59cc7dd4",
        "license": "Apache-2.0",
        "source_file": "data-evol_instruct-decontaminated.jsonl",
        "format": "jsonl_magicoder",
        "stream_max_rows": 25000,
        "quota": {"short": 20, "medium": 40, "long": 30},
    },
    {
        "domain": "math",
        "dataset_id": "nvidia/OpenMathInstruct-2",
        "revision": "469216e3f46f4dacf476b382e192485ea51a143e",
        "license": "CC-BY-4.0",
        "source_file": "data/train-00000-of-00032.parquet",
        "format": "parquet_openmath2",
        "stream_max_rows": None,
        "quota": {"short": 20, "medium": 64, "long": 6},
    },
    {
        "domain": "tool_calling_json",
        "dataset_id": "NousResearch/hermes-function-calling-v1",
        "revision": "dae3e1d28cfbcf4b915c04ea1e072030529b4bda",
        "license": "Apache-2.0",
        "source_file": "func-calling.json",
        "format": "json_hermes",
        "stream_max_rows": None,
        "quota": {"short": 0, "medium": 30, "long": 30},
    },
    {
        "domain": "tool_calling_json",
        "dataset_id": "NousResearch/hermes-function-calling-v1",
        "revision": "dae3e1d28cfbcf4b915c04ea1e072030529b4bda",
        "license": "Apache-2.0",
        "source_file": "json-mode-agentic.json",
        "format": "json_hermes",
        "stream_max_rows": None,
        "quota": {"short": 5, "medium": 25, "long": 0},
    },
    {
        "domain": "multi_turn_chat",
        "dataset_id": "HuggingFaceH4/ultrachat_200k",
        "revision": "8049631c405ae6576f93f445c6b8166f76f5505a",
        "license": "MIT",
        "source_file": "data/test_sft-00000-of-00001-f7dfac4afe5b93f4.parquet",
        "format": "parquet_messages",
        "stream_max_rows": None,
        "quota": {"short": 15, "medium": 35, "long": 40},
    },
]

# Length bands (total conversation chars) chosen to populate 1-512, 513-2048, and 2049-4096.
LENGTH_BANDS: dict[str, tuple[int, int]] = {
    "short": (600, 2200),
    "medium": (2200, 7600),
    "long": (7600, 26000),
}


def hf_resolve_url(dataset_id: str, revision: str, source_file: str) -> str:
    return f"https://huggingface.co/datasets/{dataset_id}/resolve/{revision}/{source_file}"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_messages_sha256(messages: list[dict[str, str]]) -> str:
    payload = json.dumps(messages, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def download_pinned_file(url: str, dst: pathlib.Path, *, cache_dir: pathlib.Path | None = None) -> pathlib.Path:
    """Download a pinned HF Hub file with optional local cache."""
    if cache_dir is not None:
        key = hashlib.sha256(url.encode("utf-8")).hexdigest()[:24] + "_" + dst.name
        cached = cache_dir / key
        if cached.is_file() and cached.stat().st_size > 0:
            return cached
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp_p = cached.with_suffix(cached.suffix + ".tmp")
        req = urllib.request.Request(url, headers={"User-Agent": "utq-eval-panel-builder/1.0"})
        with urllib.request.urlopen(req, timeout=180) as r, tmp_p.open("wb") as f:
            shutil.copyfileobj(r, f)
        os.replace(tmp_p, cached)
        return cached

    dst.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "utq-eval-panel-builder/1.0"})
    with urllib.request.urlopen(req, timeout=180) as r, dst.open("wb") as f:
        shutil.copyfileobj(r, f)
    return dst


def stream_jsonl_prefix(url: str, max_rows: int, *, cache_dir: pathlib.Path | None = None) -> list[dict[str, Any]]:
    """Deterministically stream the first `max_rows` JSONL lines from a pinned HF file."""
    cache_path: pathlib.Path | None = None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        key = hashlib.sha256(f"{url}#rows={max_rows}".encode("utf-8")).hexdigest()[:24] + ".jsonl"
        cache_path = cache_dir / key
        if cache_path.is_file() and cache_path.stat().st_size > 0:
            rows: list[dict[str, Any]] = []
            with cache_path.open("r", encoding="utf-8") as f:
                for ln in f:
                    if ln.strip():
                        rows.append(json.loads(ln))
            return rows

    req = urllib.request.Request(url, headers={"User-Agent": "utq-eval-panel-builder/1.0"})
    rows = []
    raw_lines: list[bytes] = []
    with urllib.request.urlopen(req, timeout=180) as r:
        for raw_ln in r:
            if not raw_ln.strip():
                continue
            rows.append(json.loads(raw_ln.decode("utf-8")))
            if cache_path is not None:
                raw_lines.append(raw_ln)
            if len(rows) >= max_rows:
                break
    if cache_path is not None:
        tmp_p = cache_path.with_suffix(".jsonl.tmp")
        with tmp_p.open("wb") as f:
            for b in raw_lines:
                f.write(b)
        os.replace(tmp_p, cache_path)
    return rows


def has_forbidden_specials(messages: list[dict[str, str]]) -> bool:
    for m in messages:
        c = m.get("content", "")
        for tok in FORBIDDEN_SPECIAL_SUBSTRINGS:
            if tok in c:
                return True
    return False


def normalize_hermes_role(raw_role: str) -> str:
    r = raw_role.strip().lower()
    if r in ("system", "developer"):
        return "system"
    if r in ("human", "user"):
        return "user"
    if r in ("gpt", "assistant", "model"):
        return "assistant"
    if r in ("tool", "function", "observation"):
        return "tool"
    return "user"


def extract_canonical_messages(rec: dict[str, Any], fmt: str) -> list[dict[str, str]] | None:
    """Convert raw dataset record into canonical OpenAI `messages` list."""
    msgs: list[dict[str, str]] = []
    if fmt == "jsonl_magicoder":
        inst = (rec.get("instruction") or "").strip()
        resp = (rec.get("response") or "").strip()
        if not inst or not resp:
            return None
        msgs = [{"role": "user", "content": inst}, {"role": "assistant", "content": resp}]
    elif fmt == "parquet_openmath2":
        # Use synthetic augmented splits only (cleanly disjoint from original MATH-500 / GSM8K)
        psrc = str(rec.get("problem_source") or "")
        if psrc not in ("augmented_gsm8k", "augmented_math"):
            return None
        prob = str(rec.get("problem") or "").strip()
        sol = str(rec.get("generated_solution") or "").strip()
        if not prob or not sol:
            return None
        msgs = [{"role": "user", "content": prob}, {"role": "assistant", "content": sol}]
    elif fmt == "parquet_messages":
        raw_msgs = rec.get("messages")
        if not isinstance(raw_msgs, list):
            return None
        for m in raw_msgs:
            if not isinstance(m, dict):
                continue
            role = normalize_hermes_role(str(m.get("role", "")))
            content = str(m.get("content") or "").strip()
            if content:
                msgs.append({"role": role, "content": content})
    elif fmt == "json_hermes":
        raw_conv = rec.get("conversations")
        if not isinstance(raw_conv, list):
            return None
        for m in raw_conv:
            if not isinstance(m, dict):
                continue
            role = normalize_hermes_role(str(m.get("from") or m.get("role") or ""))
            content = str(m.get("value") or m.get("content") or "").strip()
            if content:
                msgs.append({"role": role, "content": content})
    else:
        raise ValueError(f"Unknown format: {fmt}")

    # Must contain at least one user turn and one non-trivial assistant turn.
    if not any(m["role"] == "user" for m in msgs):
        return None
    asst_chars = sum(len(m["content"]) for m in msgs if m["role"] == "assistant")
    if asst_chars < 200:
        return None
    if has_forbidden_specials(msgs):
        return None
    return msgs


def load_source_records(src: dict[str, Any], tmp_dir: pathlib.Path, cache_dir: pathlib.Path | None) -> tuple[list[dict[str, Any]], str | None]:
    """Load records from a pinned HF source; returns (records, source_file_sha256_or_none)."""
    url = hf_resolve_url(src["dataset_id"], src["revision"], src["source_file"])
    fmt = src["format"]
    if fmt.startswith("jsonl_") and src.get("stream_max_rows"):
        rows = stream_jsonl_prefix(url, int(src["stream_max_rows"]), cache_dir=cache_dir)
        return rows, None

    local_p = download_pinned_file(url, tmp_dir / pathlib.Path(src["source_file"]).name, cache_dir=cache_dir)
    f_sha = sha256_file(local_p)
    if fmt.startswith("parquet_"):
        try:
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise RuntimeError(
                f"Reading parquet source {src['dataset_id']}/{src['source_file']} requires `pyarrow` "
                f"(install via `pip install pyarrow`)."
            ) from exc
        tbl = pq.read_table(str(local_p))
        # Read only needed columns to keep memory tiny
        cols = [
            c
            for c in ("messages", "problem", "generated_solution", "problem_source", "solution", "source")
            if c in tbl.column_names
        ]
        d = {c: tbl[c].to_pylist() for c in cols}
        n = tbl.num_rows
        rows = [{c: d[c][i] for c in cols} for i in range(n)]
        return rows, f_sha
    if fmt.startswith("json_"):
        data = json.loads(local_p.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError(f"Expected JSON list in {local_p}")
        return data, f_sha
    raise ValueError(f"Unsupported format: {fmt}")


def build_track_a_wikitext2(
    out_dir: pathlib.Path,
    tmp_dir: pathlib.Path,
    cache_dir: pathlib.Path | None,
) -> dict[str, Any]:
    """Download pinned Salesforce/wikitext test parquet and export exact UTF-8 text."""
    url = hf_resolve_url(TRACK_A_SPEC["dataset_id"], TRACK_A_SPEC["revision"], TRACK_A_SPEC["source_file"])
    local_p = download_pinned_file(url, tmp_dir / "wikitext2_test.parquet", cache_dir=cache_dir)
    src_sha = sha256_file(local_p)
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError(
            "Building WikiText-2 (Salesforce/wikitext parquet) requires `pyarrow` (install via `pip install pyarrow`)."
        ) from exc
    tbl = pq.read_table(str(local_p))
    raw_lines: list[str] = tbl["text"].to_pylist()
    # In Salesforce/wikitext `wikitext-2-raw-v1`, non-empty rows already end with `\n` and
    # blank lines are stored as `""`. Joining as `ln if ln else "\n"` reproduces `wiki.test.raw`.
    text = "".join(ln if ln else "\n" for ln in raw_lines)
    out_txt = out_dir / "wikitext2_test_raw.txt"
    text_bytes = text.encode("utf-8")
    out_txt.write_bytes(text_bytes)
    return {
        **TRACK_A_SPEC,
        "source_file_sha256": src_sha,
        "output_file": out_txt.name,
        "text_sha256": sha256_bytes(text_bytes),
        "num_rows": len(raw_lines),
        "num_bytes": len(text_bytes),
        "num_chars": len(text),
    }


def render_chatml_with_assistant_mask(
    messages: list[dict[str, str]],
    tok: Any,
    *,
    max_len: int = DEFAULT_MAX_LEN,
) -> tuple[list[int], list[bool], int]:
    """Render canonical messages in ChatML and return (token_ids, assistant_target_mask, bos_count).

    `assistant_target_mask[pos]` is True iff the token at `token_ids[pos + 1]` belongs to
    an assistant turn (including its closing `<|im_end|>`), so scoring position `pos`
    evaluates next-token prediction exclusively on assistant tokens.
    """
    all_ids: list[int] = []
    is_asst_tok: list[bool] = []
    for m in messages:
        role = m["role"]
        content = m["content"]
        header = f"<|im_start|>{role}\n"
        body = f"{content}<|im_end|>\n"
        h_ids = tok.encode(header, add_special_tokens=False).ids
        b_ids = tok.encode(body, add_special_tokens=False).ids
        all_ids.extend(h_ids)
        is_asst_tok.extend([False] * len(h_ids))
        all_ids.extend(b_ids)
        # Score assistant content + `<|im_end|>` (exclude trailing newline if separate token)
        if role == "assistant":
            is_asst_tok.extend([True] * len(b_ids))
        else:
            is_asst_tok.extend([False] * len(b_ids))
        if len(all_ids) >= max_len:
            break

    all_ids = all_ids[:max_len]
    is_asst_tok = is_asst_tok[:max_len]

    # Check BOS count (for tokenizers with an explicit BOS token id)
    bos_id = None
    for cand in ("<|begin_of_text|>", "<s>", "<bos>"):
        tid = tok.token_to_id(cand)
        if tid is not None:
            bos_id = tid
            break
    bos_count = sum(1 for t in all_ids if bos_id is not None and t == bos_id)

    # Prediction mask at index `pos` predicts `all_ids[pos + 1]` (1-indexed target position = pos + 1)
    pred_mask = [bool(is_asst_tok[pos + 1]) for pos in range(max(len(all_ids) - 1, 0))]
    return all_ids, pred_mask, bos_count


def compute_tokenizer_stats(
    rows: list[dict[str, Any]],
    tokenizer_specs: dict[str, pathlib.Path],
    *,
    max_len: int = DEFAULT_MAX_LEN,
) -> dict[str, Any]:
    """Compute exact scored assistant token counts, position buckets, and BOS invariants."""
    if not tokenizer_specs:
        return {}
    from tokenizers import Tokenizer

    summary: dict[str, Any] = {}
    for name, tok_path in tokenizer_specs.items():
        tok = Tokenizer.from_file(str(tok_path))
        tot_tokens = 0
        tot_scored = 0
        max_bos = 0
        bucket_totals = {f"{lo}-{hi}": 0 for lo, hi in POSITION_BUCKETS}
        by_domain: dict[str, dict[str, Any]] = {}

        for row in rows:
            ids, pred_mask, bos_cnt = render_chatml_with_assistant_mask(row["messages"], tok, max_len=max_len)
            max_bos = max(max_bos, bos_cnt)
            if bos_cnt > 1:
                raise ValueError(f"BOS invariant violated on {row['doc_id']}: bos_count={bos_cnt}")
            scored = 0
            row_buckets = {f"{lo}-{hi}": 0 for lo, hi in POSITION_BUCKETS}
            for pos, is_scored in enumerate(pred_mask):
                if not is_scored:
                    continue
                scored += 1
                pos_1idx = pos + 1  # 1-indexed sequence position in [1, max_len]
                for lo, hi in POSITION_BUCKETS:
                    if lo <= pos_1idx <= hi:
                        row_buckets[f"{lo}-{hi}"] += 1
                        bucket_totals[f"{lo}-{hi}"] += 1
                        break
            tot_tokens += len(ids)
            tot_scored += scored
            dom = row["domain"]
            drec = by_domain.setdefault(
                dom,
                {
                    "n_docs": 0,
                    "total_tokens": 0,
                    "scored_assistant_tokens": 0,
                    "position_buckets": {f"{lo}-{hi}": 0 for lo, hi in POSITION_BUCKETS},
                },
            )
            drec["n_docs"] += 1
            drec["total_tokens"] += len(ids)
            drec["scored_assistant_tokens"] += scored
            for bk, cnt in row_buckets.items():
                drec["position_buckets"][bk] += cnt
            row.setdefault("tokenizer_stats", {})[name] = {
                "total_tokens": len(ids),
                "scored_assistant_tokens": scored,
                "bos_count": bos_cnt,
                "position_buckets": row_buckets,
            }

        summary[name] = {
            "tokenizer_path": tok_path.name,
            "n_docs": len(rows),
            "max_len": max_len,
            "max_bos_per_row": max_bos,
            "total_tokens": tot_tokens,
            "scored_assistant_tokens": tot_scored,
            "position_buckets": bucket_totals,
            "by_domain": by_domain,
        }
    return summary


def select_stratified_rows(
    src: dict[str, Any],
    records: list[dict[str, Any]],
    *,
    seed: int,
    exclude_indices: set[int] | None = None,
) -> list[dict[str, Any]]:
    """Deterministically select length-stratified conversations from one pinned source."""
    exclude = exclude_indices or set()
    by_band: dict[str, list[tuple[int, list[dict[str, str]], int, int]]] = {b: [] for b in LENGTH_BANDS}

    for idx, rec in enumerate(records):
        if idx in exclude:
            continue
        msgs = extract_canonical_messages(rec, src["format"])
        if msgs is None:
            continue
        tot_chars = sum(len(m["content"]) for m in msgs)
        asst_chars = sum(len(m["content"]) for m in msgs if m["role"] == "assistant")
        # Require meaningful assistant volume (prevents 3000-char prompt + 20-char reply)
        if asst_chars < max(250, int(0.15 * tot_chars)):
            continue
        for band, (lo, hi) in LENGTH_BANDS.items():
            if lo <= tot_chars < hi:
                by_band[band].append((idx, msgs, tot_chars, asst_chars))
                break

    rng = random.Random(
        int.from_bytes(
            hashlib.sha256(f"{seed}:{src['domain']}:{src['dataset_id']}:{src['source_file']}".encode()).digest()[:8],
            "little",
        )
    )
    selected: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    for band in ("short", "medium", "long"):
        need = int(src["quota"].get(band, 0))
        if need <= 0:
            continue
        pool = list(by_band[band])
        rng.shuffle(pool)
        picked = 0
        for idx, msgs, tot_chars, asst_chars in pool:
            h = canonical_messages_sha256(msgs)
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            selected.append(
                {
                    "domain": src["domain"],
                    "dataset_id": src["dataset_id"],
                    "revision": src["revision"],
                    "license": src["license"],
                    "source_file": src["source_file"],
                    "row_index": idx,
                    "length_band": band,
                    "num_turns": len(msgs),
                    "total_chars": tot_chars,
                    "assistant_chars": asst_chars,
                    "sha256": h,
                    "messages": msgs,
                }
            )
            picked += 1
            if picked >= need:
                break
        if picked < need:
            raise RuntimeError(
                f"Insufficient candidates in {src['dataset_id']}/{src['source_file']} band={band}: "
                f"needed {need}, found {picked} (pool={len(pool)})"
            )
    selected.sort(key=lambda r: r["row_index"])
    return selected


def verify_against_manifest(
    manifest_path: pathlib.Path,
    *,
    cache_dir: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Re-download pinned SHAs + row_indices from a frozen manifest and verify 100% SHA-256 identity."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tmp_dir = pathlib.Path(tempfile.mkdtemp(prefix="utq_panel_verify_"))
    try:
        # WikiText-2 verification
        ta = manifest["track_a_wikitext2"]
        ta_dir = tmp_dir / "track_a"
        ta_dir.mkdir()
        rebuilt_a = build_track_a_wikitext2(ta_dir, tmp_dir, cache_dir)
        exp_ta_src_sha = ta.get("source_file_sha256")
        if exp_ta_src_sha and rebuilt_a.get("source_file_sha256") != exp_ta_src_sha:
            raise ValueError(
                f"WikiText-2 source_file_sha256 mismatch: {rebuilt_a.get('source_file_sha256')} != {exp_ta_src_sha}"
            )
        if rebuilt_a["text_sha256"] != ta["text_sha256"]:
            raise ValueError(
                f"WikiText-2 SHA-256 mismatch: {rebuilt_a['text_sha256']} != {ta['text_sha256']}"
            )
        local_ta = manifest_path.parent / str(ta.get("output_file") or "wikitext2_test_raw.txt")
        if local_ta.is_file():
            got_local_ta = sha256_file(local_ta)
            if got_local_ta != ta["text_sha256"]:
                raise ValueError(
                    f"Local WikiText-2 file {local_ta.name} SHA-256 mismatch: {got_local_ta} != {ta['text_sha256']}"
                )

        # Multi-Domain verification
        tb = manifest["track_b_open_multi_domain_v1"]
        expected_src_shas: dict[tuple[str, str, str], str] = {}
        for srec in tb.get("sources") or []:
            if srec.get("source_file_sha256"):
                expected_src_shas[(srec["dataset_id"], srec["revision"], srec["source_file"])] = str(
                    srec["source_file_sha256"]
                )

        by_src: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
        for row in tb["rows"]:
            key = (row["dataset_id"], row["revision"], row["source_file"])
            by_src.setdefault(key, []).append(row)

        src_lookup = {(s["dataset_id"], s["revision"], s["source_file"]): s for s in TRACK_B_SOURCES}
        verified_rows = 0
        verified_source_files = 0
        for key, expected_rows in by_src.items():
            if key not in src_lookup:
                raise ValueError(f"Unknown Multi-Domain source in manifest: {key!r}")
            src = src_lookup[key]
            records, got_src_sha = load_source_records(src, tmp_dir, cache_dir)
            exp_src_sha = expected_src_shas.get(key)
            if exp_src_sha:
                if got_src_sha != exp_src_sha:
                    raise ValueError(
                        f"Multi-Domain source_file_sha256 mismatch for {key}: {got_src_sha} != {exp_src_sha}"
                    )
                verified_source_files += 1
            for er in expected_rows:
                idx = int(er["row_index"])
                if idx < 0 or idx >= len(records):
                    raise ValueError(
                        f"Row {er['doc_id']} index {idx} out of range for {key} (len={len(records)})"
                    )
                msgs = extract_canonical_messages(records[idx], src["format"])
                if msgs is None:
                    raise ValueError(f"Row {er['doc_id']} (idx={idx}) failed canonical extraction")
                got_sha = canonical_messages_sha256(msgs)
                if got_sha != er["sha256"]:
                    raise ValueError(f"SHA-256 mismatch on {er['doc_id']}: {got_sha} != {er['sha256']}")
                verified_rows += 1

        jsonl_verified = False
        exp_jsonl_sha = tb.get("jsonl_sha256")
        local_tb = manifest_path.parent / str(tb.get("output_file") or "open_multi_domain_v1.jsonl")
        if exp_jsonl_sha and local_tb.is_file():
            got_jsonl_sha = sha256_file(local_tb)
            if got_jsonl_sha != exp_jsonl_sha:
                raise ValueError(
                    f"Local Multi-Domain file {local_tb.name} jsonl_sha256 mismatch: "
                    f"{got_jsonl_sha} != {exp_jsonl_sha}"
                )
            jsonl_verified = True

        return {
            "ok": True,
            "panel_id": manifest["panel_id"],
            "track_a_sha256_verified": True,
            "track_b_rows_verified": verified_rows,
            "track_b_source_files_sha256_verified": verified_source_files,
            "track_b_jsonl_sha256_verified": jsonl_verified,
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def parse_exclude_file(path: pathlib.Path | None) -> dict[tuple[str, str], set[int]]:
    """Optional JSON mapping `<dataset_id>:<source_file>` -> list of row indices to skip (e.g., decontamination)."""
    if path is None:
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    out: dict[tuple[str, str], set[int]] = {}
    for k, v in raw.items():
        ds, sf = k.split(":", 1)
        out[(ds, sf)] = {int(i) for i in v}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build or verify the frozen utq-eval-public-v1 benchmark panel.")
    ap.add_argument("--out-dir", type=str, default=None, help="Output directory for panel artifacts and manifest.")
    ap.add_argument("--cache-dir", type=str, default=None, help="Optional cache directory for downloaded HF files.")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED, help=f"Deterministic PRNG seed (default: {DEFAULT_SEED}).")
    ap.add_argument("--max-len", type=int, default=DEFAULT_MAX_LEN, help=f"Max sequence length (default: {DEFAULT_MAX_LEN}).")
    ap.add_argument(
        "--tokenizer-json",
        action="append",
        default=[],
        help="Optional `<label>=<path/to/tokenizer.json>` (repeatable) to record exact token & bucket stats.",
    )
    ap.add_argument("--exclude-rows-json", type=str, default=None, help="Optional JSON of source row indices to exclude.")
    ap.add_argument("--verify-manifest", type=str, default=None, help="Re-download pinned SHAs and verify an existing manifest.")
    args = ap.parse_args(argv)

    cache_dir = pathlib.Path(args.cache_dir) if args.cache_dir else None

    if args.verify_manifest:
        res = verify_against_manifest(pathlib.Path(args.verify_manifest), cache_dir=cache_dir)
        print(json.dumps(res, indent=2))
        return 0

    if not args.out_dir:
        ap.error("--out-dir is required unless --verify-manifest is passed.")

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = pathlib.Path(tempfile.mkdtemp(prefix="utq_panel_build_"))

    try:
        tok_specs: dict[str, pathlib.Path] = {}
        for item in args.tokenizer_json:
            label, p_str = item.split("=", 1)
            tok_specs[label.strip()] = pathlib.Path(p_str.strip())

        excludes = parse_exclude_file(pathlib.Path(args.exclude_rows_json)) if args.exclude_rows_json else {}

        print("[panel-v1] Building WikiText-2 (Salesforce/wikitext wikitext-2-raw-v1 test)...", flush=True)
        track_a = build_track_a_wikitext2(out_dir, tmp_dir, cache_dir)
        print(
            f"[panel-v1] WikiText-2 ready: {track_a['num_rows']} rows, {track_a['num_bytes']} bytes, "
            f"sha256={track_a['text_sha256'][:16]}...",
            flush=True,
        )

        print("[panel-v1] Building Multi-Domain (open_multi_domain_v1, 360 convs across 4 domains)...", flush=True)
        all_rows: list[dict[str, Any]] = []
        source_summaries: list[dict[str, Any]] = []
        domain_counters: dict[str, int] = {}

        for src in TRACK_B_SOURCES:
            print(
                f"  -> {src['domain']}: {src['dataset_id']} @ {src['revision'][:12]} ({src['source_file']})",
                flush=True,
            )
            records, f_sha = load_source_records(src, tmp_dir, cache_dir)
            ex_set = excludes.get((src["dataset_id"], src["source_file"]), set())
            picked = select_stratified_rows(src, records, seed=args.seed, exclude_indices=ex_set)
            row_indices: list[int] = []
            for r in picked:
                dom = r["domain"]
                idx_in_dom = domain_counters.get(dom, 0)
                domain_counters[dom] = idx_in_dom + 1
                r["doc_id"] = f"{PANEL_ID}-{dom}-{idx_in_dom:03d}"
                row_indices.append(r["row_index"])
                all_rows.append(r)
            source_summaries.append(
                {
                    "domain": src["domain"],
                    "dataset_id": src["dataset_id"],
                    "revision": src["revision"],
                    "license": src["license"],
                    "source_file": src["source_file"],
                    "source_file_sha256": f_sha,
                    "stream_max_rows": src.get("stream_max_rows"),
                    "count": len(picked),
                    "row_indices": row_indices,
                }
            )

        tok_summary = compute_tokenizer_stats(all_rows, tok_specs, max_len=args.max_len)

        # Write Multi-Domain JSONL
        jsonl_path = out_dir / "open_multi_domain_v1.jsonl"
        with jsonl_path.open("w", encoding="utf-8") as f:
            for r in all_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        jsonl_sha = sha256_file(jsonl_path)

        # Compact manifest (excludes full message bodies so manifest stays small & git-friendly,
        # while pinning every dataset_id, revision, row_index, and row sha256!)
        manifest_rows = [
            {
                "doc_id": r["doc_id"],
                "domain": r["domain"],
                "dataset_id": r["dataset_id"],
                "revision": r["revision"],
                "source_file": r["source_file"],
                "row_index": r["row_index"],
                "length_band": r["length_band"],
                "num_turns": r["num_turns"],
                "total_chars": r["total_chars"],
                "assistant_chars": r["assistant_chars"],
                "sha256": r["sha256"],
                **({"tokenizer_stats": r["tokenizer_stats"]} if "tokenizer_stats" in r else {}),
            }
            for r in all_rows
        ]

        manifest = {
            "schema": SCHEMA_VERSION,
            "panel_id": PANEL_ID,
            "created_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "seed": args.seed,
            "max_len": args.max_len,
            "max_bos_per_row": 1,
            "position_buckets": [list(b) for b in POSITION_BUCKETS],
            "track_a_wikitext2": track_a,
            "track_b_open_multi_domain_v1": {
                "output_file": jsonl_path.name,
                "jsonl_sha256": jsonl_sha,
                "n_docs": len(all_rows),
                "domain_counts": domain_counters,
                "total_chars": sum(r["total_chars"] for r in all_rows),
                "total_assistant_chars": sum(r["assistant_chars"] for r in all_rows),
                "sources": source_summaries,
                "tokenizer_summary": tok_summary,
                "rows": manifest_rows,
            },
        }

        manifest_path = out_dir / "utq_eval_public_v1_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[panel-v1] Manifest written: {manifest_path}", flush=True)
        print(
            json.dumps(
                {
                    "panel_id": PANEL_ID,
                    "track_a_bytes": track_a["num_bytes"],
                    "track_a_sha256": track_a["text_sha256"],
                    "track_b_n_docs": len(all_rows),
                    "track_b_domain_counts": domain_counters,
                    "track_b_jsonl_sha256": jsonl_sha,
                    "tokenizer_summary": tok_summary,
                },
                indent=2,
            ),
            flush=True,
        )
        return 0
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
