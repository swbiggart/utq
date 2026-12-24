# SPDX-License-Identifier: Apache-2.0
"""Eval-disjoint multi-domain PV-Tuning corpus builder with boilerplate-aware tool-call scrubbing.

Supports built-in `--dataset pv-mix` (4,000 target docs balanced across `code`, `math`, `prose`,
`multilingual`, and `agentic_tools` from open HF datasets, with injectable offline loader for tests).

Boilerplate-aware tool-call scrubbing (`strip_tool_call_boilerplate`):
  Applied ONLY during overlap fingerprinting (raw JSONL rows stay intact):
  1. Strips canonical Qwen / ChatML / Tekken `<tools>...</tools>` and `[AVAILABLE_TOOLS]...[/AVAILABLE_TOOLS]`
     JSON tool-schema blocks, plus leading `[system] ...` / `<|im_start|>system ... <|im_end|>` / `<<SYS>>...<</SYS>>`
     system-prompt framing headers.
  2. Strips canonical `# Tools` preamble lines (`You may call one or more functions...`,
     `You are provided with function signatures within <tools></tools> XML tags:`,
     `For each function call, return a json object...`).
  3. Strips structural role/framing tokens (`<|im_start|>role`, `<|im_end|>`, `[INST]`, `[/INST]`,
     `<tool_call>`, `</tool_call>`, `<tool_response>`, `</tool_response>`, `[TOOL_CALLS]`, `[TOOL_RESULTS]`).
  4. Preserves ALL user, assistant, and tool-call payload text, enforcing 0-overlap across exact normalized
     SHA-256, normalized 12-gram, and 64-char substring detectors plus mandatory fail-closed post-write re-audit.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import pathlib
import random
import re
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .._core.paths import atomic_write_binary_stream, write_json_atomic
from ._corpus_io import (
    CorpusContaminationError,
    CorpusGuardError,
    HfDatasetLoader,
    assert_corpus_output_allowed,
    default_hf_dataset_loader,
    extract_text_from_record,
    load_source_texts,
    load_texts_from_path,
    sha256_file,
)
from .config import CANONICAL_DOMAINS, PV_MIX_DATASET_NAME

DEFAULT_TARGET_DOCS = 4000
RECOMMENDED_MIN_DOCS = 4000
RECOMMENDED_MAX_DOCS = 8000
DEFAULT_NGRAM_SIZE = 12
DEFAULT_SUBSTRING_CHARS = 64
DEFAULT_SEED = 42
DEFAULT_MIN_CHARS = 16

PV_MIX_DATASET_SPECS: tuple[tuple[str, str], ...] = (
    ("code", "hf:iamtarun/python_code_instructions_18k_alpaca:default:train"),
    ("math", "hf:HuggingFaceTB/finemath:finemath-4plus:train"),
    ("prose", "hf:HuggingFaceFW/fineweb-edu:sample-10BT:train"),
    ("multilingual", "hf:CohereForAI/aya_dataset:default:train"),
    ("agentic_tools", "hf:glaiveai/glaive-function-calling-v2:default:train"),
)

_WS_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"\w+", re.UNICODE)

_HASH_TOOLS_HEADER_RE = re.compile(r"(?m)^#\s*Tools\s*$", re.IGNORECASE)
_COMPACT_TOOL_BLOCK_RE = re.compile(
    r"<tools\b[^>]*>(.*?)</tools>|\[AVAILABLE_TOOLS\](.*?)\[/AVAILABLE_TOOLS\]",
    re.IGNORECASE | re.DOTALL,
)
_ALLOWED_TOOL_SCHEMA_KEYS: frozenset[str] = frozenset({"type", "function", "name", "description", "parameters"})
_BOILERPLATE_PHRASE_RES: tuple[re.Pattern[str], ...] = (
    re.compile(r"you may call one or more functions to assist with the user query\.?", re.IGNORECASE),
    re.compile(r"you are provided with function signatures within\s*(?:<tools>\s*</tools>)?\s*xml tags:?", re.IGNORECASE),
    re.compile(
        r"for each function call,?\s*return a json object with function name and arguments within\s*"
        r"(?:<tool_call>\s*</tool_call>)?\s*xml tags:?",
        re.IGNORECASE,
    ),
    re.compile(r"you are a helpful assistant\.?", re.IGNORECASE),
)
_FRAMING_TAG_RE = re.compile(
    r"<\|im_start\|>\s*(?:system|user|assistant|tool)?\b|<\|im_end\|>|\[/?INST\]|"
    r"\[/?(?:system|user|assistant|TOOL_CALLS|TOOL_RESULTS|AVAILABLE_TOOLS)\]|"
    r"</?(?:tool_call|tool_response|tools)>|<<SYS>>|<</SYS>>",
    re.IGNORECASE,
)


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def normalize_text(text: str) -> str:
    """Canonical text normalization: NFKC, lowercase, collapsed whitespace, stripped."""
    return _WS_RE.sub(" ", unicodedata.normalize("NFKC", str(text))).strip().lower()


def _compact_schema_strings_ok(node: Any) -> bool:
    if isinstance(node, str):
        return len(node) < 48 and len(_WORD_RE.findall(node)) < 8
    if isinstance(node, Mapping):
        return all(_compact_schema_strings_ok(k) and _compact_schema_strings_ok(v) for k, v in node.items())
    if isinstance(node, list):
        return all(_compact_schema_strings_ok(v) for v in node)
    return node is None or isinstance(node, (bool, int, float))


def _is_compact_tool_schema_item(item: Any) -> bool:
    if not isinstance(item, dict):
        return False
    if not set(item.keys()).issubset(_ALLOWED_TOOL_SCHEMA_KEYS):
        return False
    if "type" in item and item["type"] != "function":
        return False
    return _compact_schema_strings_ok(item)


def _strip_compact_tool_schema_blocks(text: str) -> str:
    def _repl(match: re.Match[str]) -> str:
        body = (match.group(1) if match.group(1) is not None else match.group(2) or "").strip()
        if not body:
            return " "
        items: list[Any]
        try:
            parsed = json.loads(body)
            items = parsed if isinstance(parsed, list) else [parsed]
        except Exception:
            items = []
            for ln in body.splitlines():
                ls = ln.strip()
                if not ls:
                    continue
                try:
                    items.append(json.loads(ls))
                except Exception:
                    return match.group(0)
        if not items or not all(_is_compact_tool_schema_item(it) for it in items):
            return match.group(0)
        return " "

    return _COMPACT_TOOL_BLOCK_RE.sub(_repl, text)


def strip_tool_call_boilerplate(text: str) -> str:
    """Strip compact JSON tool schemas, framing tags, header line, and boilerplate phrases only."""
    cleaned = _strip_compact_tool_schema_blocks(str(text))
    cleaned = _HASH_TOOLS_HEADER_RE.sub(" ", cleaned)
    for rx in _BOILERPLATE_PHRASE_RES:
        cleaned = rx.sub(" ", cleaned)
    cleaned = _FRAMING_TAG_RE.sub(" ", cleaned)
    norm = normalize_text(cleaned)
    return norm if norm else normalize_text(text)


def normalized_sha256(text: str) -> str:
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def tokenize_normalized(norm_text: str) -> list[str]:
    return _WORD_RE.findall(norm_text)


@dataclass
class EvalOverlapIndex:
    """Exact fail-closed overlap scrubber supporting SHA-256, 12-gram, and 64-char substring checks."""

    ngram_size: int = DEFAULT_NGRAM_SIZE
    substring_chars: int = DEFAULT_SUBSTRING_CHARS
    strip_tool_boilerplate: bool = True
    exact_hashes: set[str] = field(default_factory=set)
    ngram_digests: set[bytes] = field(default_factory=set)
    eval_norm_docs: list[str] = field(default_factory=list)
    eval_doc_splits: list[str] = field(default_factory=list)
    _anchor_len: int = field(init=False)
    _anchor_map: dict[str, list[tuple[int, int]]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.ngram_size, bool) or int(self.ngram_size) < 1:
            raise ValueError(f"ngram_size must be an integer >= 1, got {self.ngram_size!r}")
        if isinstance(self.substring_chars, bool) or int(self.substring_chars) < 1:
            raise ValueError(f"substring_chars must be an integer >= 1, got {self.substring_chars!r}")
        self.ngram_size, self.substring_chars = int(self.ngram_size), int(self.substring_chars)
        self._anchor_len = max(1, self.substring_chars // 2)

    @staticmethod
    def _ngram_digest(tokens_slice: Sequence[str]) -> bytes:
        return hashlib.blake2b("\x1f".join(tokens_slice).encode("utf-8"), digest_size=16).digest()

    def _fingerprint_text(self, text: str) -> str:
        return strip_tool_call_boilerplate(text) if self.strip_tool_boilerplate else normalize_text(text)

    def add_eval_document(self, text: str, *, split_name: str = "eval") -> bool:
        raw_norm = normalize_text(text)
        fp_norm = self._fingerprint_text(text)
        if not raw_norm and not fp_norm:
            return False
        doc_id = len(self.eval_norm_docs)
        self.eval_norm_docs.append(fp_norm)
        self.eval_doc_splits.append(split_name)
        if raw_norm:
            self.exact_hashes.add(hashlib.sha256(raw_norm.encode("utf-8")).hexdigest())
        if fp_norm:
            self.exact_hashes.add(hashlib.sha256(fp_norm.encode("utf-8")).hexdigest())
        toks, n = tokenize_normalized(fp_norm), self.ngram_size
        for i in range(max(0, len(toks) - n + 1)):
            self.ngram_digests.add(self._ngram_digest(toks[i : i + n]))
        m, b = self.substring_chars, self._anchor_len
        if len(fp_norm) >= m:
            for off in range(0, len(fp_norm) - b + 1, b):
                self._anchor_map.setdefault(fp_norm[off : off + b], []).append((doc_id, off))
        return True

    def _has_substring_overlap(self, norm: str) -> str | None:
        m, b = self.substring_chars, self._anchor_len
        if len(norm) < m or not self._anchor_map:
            return None
        max_ext, n_len = m - b, len(norm)
        for j in range(0, n_len - b + 1):
            hits = self._anchor_map.get(norm[j : j + b])
            if not hits:
                continue
            for doc_id, e_off in hits:
                ed = self.eval_norm_docs[doc_id]
                l_lim, left = min(j, e_off, max_ext), 0
                while left < l_lim and norm[j - 1 - left] == ed[e_off - 1 - left]:
                    left += 1
                r_lim, right = min(n_len - (j + b), len(ed) - (e_off + b), max_ext), 0
                while right < r_lim and norm[j + b + right] == ed[e_off + b + right]:
                    right += 1
                if left + b + right >= m:
                    return self.eval_doc_splits[doc_id]
        return None

    def check_overlap(self, text: str) -> tuple[str | None, str | None]:
        """Return `(reason, detail)` if `text` overlaps any indexed eval doc, else `(None, None)`."""
        raw_norm = normalize_text(text)
        fp_norm = self._fingerprint_text(text)
        if not raw_norm or not fp_norm:
            return "empty_or_too_short", None
        for cand in (raw_norm, fp_norm):
            h = hashlib.sha256(cand.encode("utf-8")).hexdigest()
            if h in self.exact_hashes:
                return "exact_sha256", h
        toks, n = tokenize_normalized(fp_norm), self.ngram_size
        if len(toks) >= n and self.ngram_digests:
            for i in range(len(toks) - n + 1):
                if self._ngram_digest(toks[i : i + n]) in self.ngram_digests:
                    return "ngram_overlap", f"{n}-gram"
        if (sub_split := self._has_substring_overlap(fp_norm)) is not None:
            return "substring_overlap", sub_split
        return None, None


def audit_corpus_jsonl(jsonl_path: str | pathlib.Path, eval_index: EvalOverlapIndex) -> dict[str, Any]:
    """Re-read `<jsonl_path>` from disk and audit EVERY document against `eval_index`."""
    p = pathlib.Path(jsonl_path)
    if not p.is_file():
        raise FileNotFoundError(f"Cannot audit missing corpus file: {p}")
    scanned, violations = 0, []
    with p.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            st = line.strip()
            if not st:
                continue
            rec = json.loads(st)
            txt = extract_text_from_record(rec)
            if not txt:
                violations.append({"line": lineno, "reason": "empty_record"})
                continue
            scanned += 1
            reason, detail = eval_index.check_overlap(txt)
            if reason is not None:
                violations.append({"line": lineno, "doc_id": rec.get("id") if isinstance(rec, Mapping) else None, "reason": reason, "detail": detail})
    return {"passed": len(violations) == 0, "scanned_docs": scanned, "violations_count": len(violations), "violations_sample": violations[:10]}


def _allocate_balanced_quotas(
    domain_pools: Mapping[str, Sequence[Any]], target_docs: int, *, ordered_domains: Sequence[str], strict_balance: bool = False
) -> dict[str, int]:
    active = [d for d in ordered_domains if d in domain_pools]
    if not active:
        raise ValueError("No domain sources provided.")
    total_avail = sum(len(domain_pools[d]) for d in active)
    if total_avail == 0:
        raise ValueError("Zero clean documents remain after eval-split scrubbing.")
    if strict_balance and total_avail < int(target_docs):
        raise ValueError(f"Insufficient clean docs ({total_avail}) to satisfy strict target_docs={target_docs}.")
    quotas, remaining, elig = {d: 0 for d in active}, min(int(target_docs), total_avail), list(active)
    while remaining > 0 and elig:
        base, rem = divmod(remaining, len(elig))
        next_elig, progressed = [], False
        for idx, dom in enumerate(elig):
            want = base + (1 if idx < rem else 0)
            take = min(want, len(domain_pools[dom]) - quotas[dom])
            if take > 0:
                quotas[dom] += take
                remaining -= take
                progressed = True
            if quotas[dom] < len(domain_pools[dom]):
                next_elig.append(dom)
        if not progressed:
            break
        elig = next_elig
    return quotas


def resolve_dataset_sources(dataset: str | None, sources: Sequence[tuple[str, str]]) -> list[tuple[str, str]]:
    """Resolve `--dataset pv-mix` into canonical 5-domain source specs (or return explicit `sources`)."""
    if dataset is not None and sources:
        raise ValueError("Specify either `dataset='pv-mix'` or explicit `sources`, not both.")
    if dataset is not None:
        if str(dataset).strip() != PV_MIX_DATASET_NAME:
            raise ValueError(f"Unsupported dataset={dataset!r}; expected {PV_MIX_DATASET_NAME!r}")
        return list(PV_MIX_DATASET_SPECS)
    return list(sources)


def build_pv_corpus(
    *,
    sources: Sequence[tuple[str, str]] = (),
    eval_splits: Sequence[tuple[str, str | pathlib.Path]],
    out_jsonl: str | pathlib.Path,
    out_manifest: str | pathlib.Path | None = None,
    dataset: str | None = None,
    target_docs: int = DEFAULT_TARGET_DOCS,
    ngram_size: int = DEFAULT_NGRAM_SIZE,
    substring_chars: int = DEFAULT_SUBSTRING_CHARS,
    min_chars: int = DEFAULT_MIN_CHARS,
    seed: int = DEFAULT_SEED,
    strict_balance: bool = False,
    strip_tool_boilerplate: bool = True,
    hf_loader: HfDatasetLoader | None = None,
    post_write_hook: Callable[[pathlib.Path], None] | None = None,
    tui: Any | None = None,
) -> dict[str, Any]:
    """Assemble, scrub (boilerplate-aware for tool calls), write, and post-write re-audit a PV corpus."""
    resolved_sources = resolve_dataset_sources(dataset, sources)
    if not resolved_sources:
        raise ValueError("At least one domain source or `dataset='pv-mix'` is required.")
    if not eval_splits:
        raise ValueError("At least one eval split is required for fail-closed scrubbing.")
    if isinstance(target_docs, bool) or int(target_docs) < 1:
        raise ValueError(f"target_docs must be an integer >= 1, got {target_docs!r}")
    if isinstance(min_chars, bool) or int(min_chars) < 1:
        raise ValueError(f"min_chars must be an integer >= 1, got {min_chars!r}")

    local_inputs = [pathlib.Path(spec).expanduser() for _d, spec in resolved_sources if not spec.startswith("hf:")]
    local_inputs.extend(pathlib.Path(sp).expanduser() for _sn, sp in eval_splits)
    out_jsonl_p = assert_corpus_output_allowed(out_jsonl, context="--out-jsonl", forbidden_inputs=local_inputs)
    out_manifest_p = (
        out_jsonl_p.with_name(out_jsonl_p.name + ".manifest.json") if out_manifest is None
        else assert_corpus_output_allowed(out_manifest, context="--out-manifest", forbidden_inputs=local_inputs)
    )
    if out_jsonl_p.resolve(strict=False) == out_manifest_p.resolve(strict=False):
        raise CorpusGuardError("--out-jsonl and --out-manifest must be distinct files.")
    tui_prog = getattr(tui, "_progress_jsonl", None) if tui is not None else None
    if tui_prog is not None:
        prog_res = pathlib.Path(tui_prog).expanduser().resolve(strict=False)
        if prog_res in (out_jsonl_p.resolve(strict=False), out_manifest_p.resolve(strict=False)):
            raise CorpusGuardError(f"--progress-jsonl collides with corpus/manifest output path: {prog_res}")

    if tui is not None:
        tui.start_stage("corpus", total=len(resolved_sources), detail="indexing eval splits")

    eval_index = EvalOverlapIndex(
        ngram_size=ngram_size, substring_chars=substring_chars, strip_tool_boilerplate=bool(strip_tool_boilerplate)
    )
    eval_meta: dict[str, dict[str, Any]] = {}
    for sname, spath in eval_splits:
        sp = pathlib.Path(spath).expanduser().resolve(strict=False)
        eval_texts = load_texts_from_path(sp, strict_records=True)
        if not eval_texts:
            raise ValueError(f"Eval split {sname!r} at {sp} yielded 0 documents; refusing empty eval split.")
        indexed = sum(1 for txt in eval_texts if eval_index.add_eval_document(txt, split_name=sname))
        panel_h = hashlib.sha256()
        for txt in eval_texts:
            panel_h.update(normalize_text(txt).encode("utf-8"))
            panel_h.update(b"\x00")
        eval_meta[sname] = {
            "path": str(sp),
            "sha256": sha256_file(sp),
            "resolved_panel_sha256": panel_h.hexdigest(),
            "doc_count": indexed,
        }

    dropped: dict[str, int] = {"exact_sha256": 0, "ngram_overlap": 0, "substring_overlap": 0, "duplicate_in_pool": 0, "empty_or_too_short": 0}
    seen_hashes: set[str] = set()
    domain_pools: dict[str, list[dict[str, Any]]] = {}
    source_digests: list[dict[str, Any]] = []

    for src_idx, (domain, spec) in enumerate(resolved_sources):
        dom = domain.strip().lower()
        if not dom:
            raise ValueError(f"Source #{src_idx} has empty domain name.")
        texts, digest, _lp = load_source_texts(
            spec,
            hf_loader=hf_loader,
            max_hf_rows=max(2048, int(target_docs)),
        )
        source_digests.append({"domain": dom, "spec": spec, "sha256": digest, "loaded_docs": len(texts)})
        pool = domain_pools.setdefault(dom, [])
        for raw_txt in texts:
            norm = normalize_text(raw_txt)
            if len(norm) < int(min_chars):
                dropped["empty_or_too_short"] += 1
                continue
            reason, _detail = eval_index.check_overlap(raw_txt)
            if reason is not None:
                dropped[reason] = dropped.get(reason, 0) + 1
                continue
            h = hashlib.sha256(norm.encode("utf-8")).hexdigest()
            if h in seen_hashes:
                dropped["duplicate_in_pool"] += 1
                continue
            seen_hashes.add(h)
            pool.append({"domain": dom, "source": spec, "text": raw_txt, "sha256": h})
        if tui is not None:
            tui.update_stage("corpus", done=src_idx + 1, total=len(resolved_sources), detail=f"{dom}={len(pool)}")

    ordered_domains = [d for d in CANONICAL_DOMAINS if d in domain_pools] + [d for d in sorted(domain_pools) if d not in CANONICAL_DOMAINS]
    rng = random.Random(int(seed))
    for dom in ordered_domains:
        domain_pools[dom].sort(key=lambda r: (r["sha256"], r["source"]))
        rng.shuffle(domain_pools[dom])

    quotas = _allocate_balanced_quotas(domain_pools, int(target_docs), ordered_domains=ordered_domains, strict_balance=strict_balance)
    selected: list[dict[str, Any]] = []
    domain_counts: dict[str, int] = {}
    for dom in ordered_domains:
        chosen = domain_pools[dom][: quotas.get(dom, 0)]
        domain_counts[dom] = len(chosen)
        selected.extend(chosen)
    rng.shuffle(selected)
    for idx, rec in enumerate(selected):
        rec["id"] = f"pv_{idx:06d}"

    def _write_jsonl(tf: Any) -> None:
        for rec in selected:
            row = {k: rec[k] for k in ("id", "domain", "source", "sha256", "text")}
            tf.write((json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8"))

    atomic_write_binary_stream(out_jsonl_p, "build_pv_corpus(--out-jsonl)", _write_jsonl)
    if post_write_hook is not None:
        post_write_hook(out_jsonl_p)

    audit_res = audit_corpus_jsonl(out_jsonl_p, eval_index)
    if not audit_res["passed"] or audit_res["scanned_docs"] != len(selected):
        out_jsonl_p.unlink(missing_ok=True)
        out_manifest_p.unlink(missing_ok=True)
        if tui is not None:
            tui.finish_stage("corpus", ok=False, detail="contamination detected")
        raise CorpusContaminationError(
            f"Post-write eval-disjoint audit FAILED: violations={audit_res['violations_count']}, "
            f"scanned_docs={audit_res['scanned_docs']} (expected {len(selected)}), "
            f"sample={audit_res['violations_sample']}. Deleted {out_jsonl_p} and refused manifest."
        )

    manifest: dict[str, Any] = {
        "schema_version": "utq.pv_corpus.v1",
        "created_utc": _utc_now_iso(),
        "dataset": dataset,
        "out_jsonl": str(out_jsonl_p),
        "out_manifest": str(out_manifest_p),
        "corpus_sha256": sha256_file(out_jsonl_p),
        "seed": int(seed),
        "target_docs": int(target_docs),
        "total_docs": len(selected),
        "within_recommended_range": RECOMMENDED_MIN_DOCS <= len(selected) <= RECOMMENDED_MAX_DOCS,
        "recommended_doc_range": [RECOMMENDED_MIN_DOCS, RECOMMENDED_MAX_DOCS],
        "ngram_size": int(ngram_size),
        "substring_chars": int(substring_chars),
        "min_chars": int(min_chars),
        "strip_tool_boilerplate": bool(strip_tool_boilerplate),
        "canonical_domains": list(CANONICAL_DOMAINS),
        "domain_counts": domain_counts,
        "source_digests": source_digests,
        "eval_splits": eval_meta,
        "dropped_counts": {**dropped, "total_dropped": sum(dropped.values())},
        "post_write_audit": audit_res,
        "zero_overlap": True,
    }
    write_json_atomic(out_manifest_p, manifest)
    if tui is not None:
        tui.finish_stage("corpus", ok=True, detail=f"{len(selected)} docs · 0-overlap")
    return manifest


__all__ = [
    "CANONICAL_DOMAINS",
    "CorpusContaminationError",
    "CorpusGuardError",
    "DEFAULT_MIN_CHARS",
    "DEFAULT_NGRAM_SIZE",
    "DEFAULT_SEED",
    "DEFAULT_SUBSTRING_CHARS",
    "DEFAULT_TARGET_DOCS",
    "EvalOverlapIndex",
    "HfDatasetLoader",
    "PV_MIX_DATASET_SPECS",
    "RECOMMENDED_MAX_DOCS",
    "RECOMMENDED_MIN_DOCS",
    "assert_corpus_output_allowed",
    "audit_corpus_jsonl",
    "build_pv_corpus",
    "default_hf_dataset_loader",
    "extract_text_from_record",
    "load_texts_from_path",
    "normalize_text",
    "normalized_sha256",
    "resolve_dataset_sources",
    "sha256_file",
    "strip_tool_call_boilerplate",
    "tokenize_normalized",
]
