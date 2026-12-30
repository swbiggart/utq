# SPDX-License-Identifier: Apache-2.0
"""Calibration preset selection, mix materialization and weighted quota helpers."""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import pathlib
import re
import sys
import urllib.request
from typing import Any, Callable, Sequence

from .. import __version__
from .._core.env import env_cache_dir
from .._core.paths import write_json_atomic
from ._parquet import _iter_parquet_text_column

CALIBRATION_DATASETS: tuple[str, ...] = ("mix", "diverse")
MIX_DEFAULT_WEIGHTS: tuple[float, float, float] = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)

MIX_EXCLUDED_EVAL_FAMILIES: tuple[str, ...] = (
    "Salesforce/wikitext",
    "ise-uiuc/Magicoder-Evol-Instruct-110K",
    "nvidia/OpenMathInstruct-2",
    "NousResearch/hermes-function-calling-v1",
    "HuggingFaceH4/ultrachat_200k",
    "TIGER-Lab/MMLU-Pro",
    # QuantMark
    "kindlingai/quantmark",
    "kindlingai/quantmark-teacher-packs",
    # Perplexity and long-context suites
    "EleutherAI/wikitext_document_level",
    "mindchain/wikitext2",
    "ptb-text-only/ptb_text_only",
    "EleutherAI/lambada_openai",
    "cimec/lambada",
    "deepmind/pg19",
    "emozilla/pg19",
    "emozilla/pg19-test",
    "NVIDIA/RULER",
    "simonjegou/ruler",
    "rbiswasfc/ruler",
    "tonychenxyz/ruler-full",
    # Math and science reasoning
    "openai/gsm8k",
    "hendrycks/competition_math",
    "EleutherAI/hendrycks_math",
    "HuggingFaceH4/MATH-500",
    "lighteval/MATH-Hard",
    "project-numina/aimo-validation-aime",
    "AI-MO/aimo-validation-aime",
    "HuggingFaceH4/aime_2024",
    "Maxwell-Jia/AIME_2024",
    "opencompass/AIME2025",
    "yentinglin/aime_2025",
    "MathArena/aime_2025",
    "gneubig/aime-1983-2024",
    "di-zhang-fdu/AIME_1983_2024",
    "Idavidrein/gpqa",
    "fingertap/GPQA-Diamond",
    # Code generation and repair
    "openai/openai_humaneval",
    "evalplus/humanevalplus",
    "bigcode/humanevalpack",
    "google-research-datasets/mbpp",
    "evalplus/mbppplus",
    "livecodebench/code_generation",
    "livecodebench/code_generation_lite",
    "livecodebench/execution-v2",
    "livecodebench/test_generation",
    "princeton-nlp/SWE-bench",
    "princeton-nlp/SWE-bench_Lite",
    "princeton-nlp/SWE-bench_Verified",
    "princeton-nlp/SWE-bench_Multimodal",
    "SWE-bench/SWE-bench",
    "SWE-bench/SWE-bench_Lite",
    "SWE-bench/SWE-bench_Verified",
    "SWE-bench/SWE-bench_Multimodal",
    # Tool use, instruction following and chat arenas
    "gorilla-llm/Berkeley-Function-Calling-Leaderboard",
    "google/IFEval",
    "wis-k/instruction-following-eval",
    "lmarena-ai/arena-hard-auto",
    "lmarena-ai/arena-hard-auto-v0.1",
    "livebench/reasoning",
    "livebench/math",
    "livebench/coding",
    "livebench/language",
    "livebench/data_analysis",
    "livebench/instruction_following",
    # Factual recall and expert knowledge
    "basicv8vc/SimpleQA",
    "OpenEvals/SimpleQA",
    "google/simpleqa-verified",
    "cais/hle",
)

MIX_SOURCES: tuple[dict[str, str], ...] = (
    {
        "role": "edu",
        "stem": "mix_edu_fineweb_edu",
        "dataset_id": "HuggingFaceFW/fineweb-edu",
        "config": "sample-10BT",
        "split": "train",
        "revision": "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9",
        "source_file": "sample/10BT/000_00000.parquet",
        "license": "ODC-By-1.0",
    },
    {
        "role": "prose",
        "stem": "mix_prose_c4",
        "dataset_id": "allenai/c4",
        "revision": "1588ec454efa1a09f29cd18ddd04fe05fc8653a2",
        "source_file": "en/c4-train.00000-of-01024.json.gz",
        "license": "ODC-By-1.0",
    },
    {
        "role": "multi_turn_chat",
        "stem": "mix_chat_oasst1",
        "dataset_id": "OpenAssistant/oasst1",
        "revision": "fdf72ae0827c1cda404aff25b6603abec9e3399b",
        "source_file": "2023-04-12_oasst_all.trees.jsonl.gz",
        "license": "Apache-2.0",
    },
)

_MIN_DOC_CHARS = 240
_WORD_RX = re.compile(r"\w+", re.UNICODE)
_HTTP_UA = f"utq-calibrate/{__version__}"


def parse_mix_weights(
    raw: str | Sequence[float] | None,
    *,
    n_corpora: int | None = None,
) -> list[float] | None:
    """Parse comma-separated or sequence positive mix weights and normalize to sum 1.0."""
    if raw is None:
        return None
    if isinstance(raw, str):
        parts = [p.strip() for p in raw.split(",") if p.strip()]
        if not parts:
            raise ValueError("--mix-weights must not be empty")
        try:
            vals = [float(p) for p in parts]
        except ValueError as exc:
            raise ValueError(f"Invalid --mix-weights {raw!r}: expected comma-separated positive numbers") from exc
    else:
        vals = [float(v) for v in raw]
    if not vals:
        raise ValueError("mix_weights must not be empty")
    if any((not math.isfinite(v)) or v <= 0.0 for v in vals):
        raise ValueError(f"mix_weights must contain only finite positive numbers, got {vals!r}")
    if n_corpora is not None and len(vals) != int(n_corpora):
        raise ValueError(
            f"Expected {int(n_corpora)} mix weights (one per calibration corpus), got {len(vals)}: {vals!r}"
        )
    tot = sum(vals)
    return [v / tot for v in vals]


def allocate_corpus_quotas(
    n_docs: int,
    n_corpora: int,
    weights: Sequence[float] | None = None,
) -> list[int]:
    """Allocate integer document quotas summing to `n_docs` across `n_corpora` corpora."""
    if n_corpora <= 0:
        raise ValueError(f"n_corpora must be > 0, got {n_corpora}")
    if n_docs < n_corpora:
        raise ValueError(f"cal_docs={n_docs} must be >= number of calibration corpora ({n_corpora})")
    if weights is None:
        base_q, rem = divmod(n_docs, n_corpora)
        return [base_q + (1 if idx < rem else 0) for idx in range(n_corpora)]

    norm = parse_mix_weights(weights, n_corpora=n_corpora)
    assert norm is not None
    # Guarantee at least 1 doc per corpus, distribute the remainder by largest-remainder method.
    remaining = n_docs - n_corpora
    raw_extra = [w * remaining for w in norm]
    quotas = [1 + int(math.floor(x)) for x in raw_extra]
    leftover = n_docs - sum(quotas)
    if leftover > 0:
        order = sorted(range(n_corpora), key=lambda i: (-(raw_extra[i] - math.floor(raw_extra[i])), i))
        for i in order[:leftover]:
            quotas[i] += 1
    return quotas


def extract_oasst1_messages(tree_obj: dict[str, Any]) -> list[dict[str, str]]:
    """Extract the highest-ranked English non-deleted root-to-leaf conversation from an OASST1 tree."""
    root = tree_obj.get("prompt")
    if not isinstance(root, dict):
        return []
    if root.get("deleted") or str(root.get("lang") or "").lower() != "en":
        return []

    messages: list[dict[str, str]] = []
    node: dict[str, Any] | None = root
    while node is not None:
        txt = str(node.get("text") or "").strip()
        role_raw = str(node.get("role") or "").lower()
        role = "user" if role_raw == "prompter" else ("assistant" if role_raw == "assistant" else "")
        if not txt or not role:
            break
        messages.append({"role": role, "content": txt})
        replies = node.get("replies")
        if not isinstance(replies, list) or not replies:
            break
        valid_replies = [
            r for r in replies
            if isinstance(r, dict)
            and not r.get("deleted")
            and str(r.get("lang") or "").lower() == "en"
            and str(r.get("text") or "").strip()
        ]
        if not valid_replies:
            break
        valid_replies.sort(
            key=lambda r: (
                0 if isinstance(r.get("rank"), (int, float)) else 1,
                float(r["rank"]) if isinstance(r.get("rank"), (int, float)) else 1e9,
                str(r.get("message_id") or ""),
            )
        )
        node = valid_replies[0]

    if len(messages) < 2:
        return []
    roles = {m["role"] for m in messages}
    if "user" not in roles or "assistant" not in roles:
        return []
    if sum(len(m["content"]) for m in messages) < _MIN_DOC_CHARS:
        return []
    return messages


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_jsonl_atomic(path: pathlib.Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _iter_gzip_jsonl(url: str) -> Any:
    """Lazily stream-decompress a `.jsonl.gz` URL via streaming `gzip.GzipFile` (multi-member + CRC verified)."""
    req = urllib.request.Request(url, headers={"User-Agent": _HTTP_UA})
    with urllib.request.urlopen(req, timeout=60) as resp:
        with gzip.GzipFile(fileobj=resp, mode="rb") as gzf:
            for raw_line in gzf:
                line = raw_line.strip()
                if line:
                    yield json.loads(line.decode("utf-8"))


def _collect_verified_gzip_jsonl(
    url: str,
    extract_fn: Callable[[dict[str, Any]], dict[str, Any] | None],
    n_target: int,
) -> list[dict[str, Any]]:
    """Collect `n_target` records and drain the full gzip stream to EOF so CRC32/ISIZE trailers always verify."""
    req = urllib.request.Request(url, headers={"User-Agent": _HTTP_UA})
    rows: list[dict[str, Any]] = []
    with urllib.request.urlopen(req, timeout=60) as resp:
        with gzip.GzipFile(fileobj=resp, mode="rb") as gzf:
            for raw_line in gzf:
                line = raw_line.strip()
                if not line:
                    continue
                obj = json.loads(line.decode("utf-8"))
                if not isinstance(obj, dict):
                    continue
                row = extract_fn(obj)
                if row is not None:
                    rows.append(row)
                    if len(rows) >= n_target:
                        break
            # Always drain remaining bytes through member EOF so gzip validates CRC32 + ISIZE trailers.
            while gzf.read(1 << 20):
                pass
    return rows


def _fetch_fineweb_edu_rows(n_target: int) -> list[dict[str, Any]]:
    """Fetch deterministic FineWeb-Edu (`sample-10BT`) prose rows from the pinned HF commit Parquet shard."""
    src = MIX_SOURCES[0]
    url = f"https://huggingface.co/datasets/{src['dataset_id']}/resolve/{src['revision']}/{src['source_file']}"
    rows: list[dict[str, Any]] = []
    for raw_txt in _iter_parquet_text_column(url, column="text"):
        txt = str(raw_txt or "").strip()
        if len(txt) >= _MIN_DOC_CHARS:
            rows.append({"text": txt})
            if len(rows) >= n_target:
                break
    if len(rows) < n_target:
        raise RuntimeError(f"FineWeb-Edu fetch returned only {len(rows)}/{n_target} valid documents")
    return rows


def _fetch_c4_rows(n_target: int) -> list[dict[str, Any]]:
    src = MIX_SOURCES[1]
    url = f"https://huggingface.co/datasets/{src['dataset_id']}/resolve/{src['revision']}/{src['source_file']}"

    def _extract_c4(obj: dict[str, Any]) -> dict[str, Any] | None:
        txt = str(obj.get("text") or "").strip()
        return {"text": txt} if len(txt) >= _MIN_DOC_CHARS else None

    rows = _collect_verified_gzip_jsonl(url, _extract_c4, n_target)
    if len(rows) < n_target:
        raise RuntimeError(f"C4 fetch returned only {len(rows)}/{n_target} valid documents")
    return rows


def _fetch_oasst1_rows(n_target: int) -> list[dict[str, Any]]:
    src = MIX_SOURCES[2]
    url = f"https://huggingface.co/datasets/{src['dataset_id']}/resolve/{src['revision']}/{src['source_file']}"

    def _extract_oasst(obj: dict[str, Any]) -> dict[str, Any] | None:
        msgs = extract_oasst1_messages(obj)
        return {"messages": msgs} if msgs else None

    rows = _collect_verified_gzip_jsonl(url, _extract_oasst, n_target)
    if len(rows) < n_target:
        raise RuntimeError(f"OASST1 fetch returned only {len(rows)}/{n_target} valid English conversations")
    return rows


def _count_valid_jsonl_docs(path: pathlib.Path) -> int | None:
    count = 0
    try:
        with path.open("r", encoding="utf-8") as fh:
            for raw in fh:
                line = raw.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if not isinstance(obj, dict):
                    return None
                count += 1
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return count


def _load_verified_mix_entries(
    manifest_path: pathlib.Path,
    paths: Sequence[pathlib.Path],
    n_each: int,
) -> dict[str, dict[str, Any]]:
    """Return cached manifest entries whose revision, source_file, doc count, and SHA-256 strictly verify."""
    if not manifest_path.is_file():
        return {}
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return {}
    if not isinstance(manifest, dict):
        return {}
    if manifest.get("schema") != "utq.calibration_corpus.v1" or manifest.get("preset") != "mix":
        return {}
    if manifest.get("zero_eval_overlap") is not None:
        return {}
    raw_corpora = manifest.get("corpora")
    if not isinstance(raw_corpora, list):
        return {}

    by_role: dict[str, dict[str, Any]] = {}
    for entry in raw_corpora:
        if isinstance(entry, dict) and isinstance(entry.get("role"), str):
            by_role[entry["role"]] = entry

    verified: dict[str, dict[str, Any]] = {}
    for src, dst in zip(MIX_SOURCES, paths):
        entry = by_role.get(src["role"])
        if entry is None or not dst.is_file() or dst.stat().st_size <= 0:
            continue
        if (
            entry.get("file") != dst.name
            or entry.get("dataset_id") != src["dataset_id"]
            or entry.get("revision") != src["revision"]
            or entry.get("source_file") != src["source_file"]
            or entry.get("docs") != n_each
        ):
            continue
        expected_sha = entry.get("sha256")
        if not isinstance(expected_sha, str) or len(expected_sha) != 64:
            continue
        if _sha256_file(dst) != expected_sha:
            continue
        if _count_valid_jsonl_docs(dst) != n_each:
            continue
        verified[src["role"]] = entry
    return verified


def materialize_mix_preset(
    *,
    docs_per_corpus: int = 256,
    cache_dir: pathlib.Path | None = None,
) -> tuple[list[pathlib.Path], pathlib.Path]:
    """Materialize or reuse cryptographically verified 3-way balanced `mix` calibration JSONL corpora."""
    n_each = max(64, int(docs_per_corpus))
    root = (pathlib.Path(cache_dir) if cache_dir is not None else (env_cache_dir() / "calibration" / "mix_v1"))
    root.mkdir(parents=True, exist_ok=True)

    paths = [root / f"{src['stem']}_{n_each}.jsonl" for src in MIX_SOURCES]
    manifest_path = root / f"mix_manifest_{n_each}.json"
    verified = _load_verified_mix_entries(manifest_path, paths, n_each)
    if len(verified) == len(MIX_SOURCES):
        return paths, manifest_path

    fetchers = (_fetch_fineweb_edu_rows, _fetch_c4_rows, _fetch_oasst1_rows)
    corpora_meta: list[dict[str, Any]] = []
    for src, dst, fetch_fn in zip(MIX_SOURCES, paths, fetchers):
        if src["role"] in verified:
            corpora_meta.append(verified[src["role"]])
            continue
        print(
            f"utq: fetching mix preset {src['role']} corpus ({src['dataset_id']}@{src['revision'][:12]}, "
            f"{n_each} docs) -> {dst}",
            file=sys.stderr,
            flush=True,
        )
        rows = fetch_fn(n_each)
        _write_jsonl_atomic(dst, rows)
        corpora_meta.append(
            {
                "role": src["role"],
                "file": dst.name,
                "docs": len(rows),
                "sha256": _sha256_file(dst),
                "dataset_id": src["dataset_id"],
                "revision": src["revision"],
                "source_file": src["source_file"],
                "license": src["license"],
            }
        )

    write_json_atomic(
        manifest_path,
        {
            "schema": "utq.calibration_corpus.v1",
            "preset": "mix",
            "zero_eval_overlap": None,
            "excluded_eval_families": list(MIX_EXCLUDED_EVAL_FAMILIES),
            "corpora": corpora_meta,
        },
    )
    return paths, manifest_path


def _iter_doc_texts(path: pathlib.Path) -> list[str]:
    texts: list[str] = []
    with path.open("r", encoding="utf-8") as fh:
        if path.suffix.lower() == ".jsonl":
            for raw in fh:
                line = raw.strip()
                if not line:
                    continue
                obj = json.loads(line)
                msgs = obj.get("messages")
                if isinstance(msgs, list) and msgs:
                    texts.append(" ".join(str(m.get("content") or "") for m in msgs if isinstance(m, dict)))
                else:
                    texts.append(str(obj.get("text") or obj.get("prompt") or obj.get("content") or ""))
        else:
            texts.append(fh.read())
    return texts


def find_ngram_overlaps(
    cal_paths: Sequence[pathlib.Path],
    eval_paths: Sequence[pathlib.Path],
    *,
    n: int = 13,
) -> dict[str, Any]:
    """Count exact word-level `n`-gram collisions between calibration corpora and evaluation files."""
    if n <= 0:
        raise ValueError(f"n must be > 0, got {n}")
    eval_grams: set[tuple[str, ...]] = set()
    for ep in eval_paths:
        for txt in _iter_doc_texts(ep):
            toks = _WORD_RX.findall(txt.lower())
            for i in range(0, len(toks) - n + 1):
                eval_grams.add(tuple(toks[i : i + n]))

    per_file: dict[str, int] = {}
    total_hits = 0
    for cp in cal_paths:
        hits = 0
        for txt in _iter_doc_texts(cp):
            toks = _WORD_RX.findall(txt.lower())
            for i in range(0, len(toks) - n + 1):
                if tuple(toks[i : i + n]) in eval_grams:
                    hits += 1
                    break
        per_file[cp.name] = hits
        total_hits += hits
    return {"ngram": n, "eval_ngram_count": len(eval_grams), "overlapping_cal_docs": total_hits, "per_file": per_file}


def calibration_limits(
    dataset: str | None, docs: int | None, tokens: int | None, *, default_docs: int = 64
) -> tuple[int, int]:
    if dataset == "diverse":
        if docs is not None and docs > 2048:
            raise ValueError("--dataset diverse accepts at most 2048 documents")
        if tokens is not None and tokens > 2048:
            raise ValueError("--dataset diverse accepts at most 2048 tokens per document")
        default_docs = 2048
    if tokens is None:
        tokens = 2048 if dataset == "diverse" else 1024
    return default_docs if docs is None else docs, tokens


def validate_preset(cfg: Any) -> None:
    if cfg.chat_template not in ("off", "auto", "on"):
        raise ValueError(f"Unsupported chat_template={cfg.chat_template!r} (expected 'off', 'auto' or 'on')")
    if cfg.dataset is None:
        return
    if cfg.dataset not in CALIBRATION_DATASETS:
        raise ValueError(f"Unsupported calibration dataset={cfg.dataset!r} (expected one of {CALIBRATION_DATASETS})")
    if cfg.cal_path is not None or cfg.mix_cal_paths:
        raise ValueError("dataset preset cannot be combined with cal_path or mix_cal_paths")
    if cfg.chat_template == "off":
        raise ValueError(f"dataset={cfg.dataset!r} includes chat 'messages' rows and cannot use chat_template='off'")
    if cfg.dataset == "diverse" and not 1 <= cfg.cal_docs <= 2048:
        raise ValueError("--dataset diverse requires --max-docs between 1 and 2048")
    if cfg.dataset == "diverse" and cfg.mix_weights is not None:
        raise ValueError("--dataset diverse has fixed quotas and cannot be combined with --mix-weights")


def resolve_preset(cfg: Any) -> tuple[list[pathlib.Path], list[float] | None]:
    validate_preset(cfg)
    if cfg.dataset == "diverse":
        from .diverse import materialize_diverse_preset

        paths, _ = materialize_diverse_preset(max_docs=cfg.cal_docs)
        return paths, None
    norm_w = parse_mix_weights(cfg.mix_weights, n_corpora=len(MIX_SOURCES))
    quotas = allocate_corpus_quotas(cfg.cal_docs, len(MIX_SOURCES), weights=norm_w)
    paths, _ = materialize_mix_preset(docs_per_corpus=max(256, max(quotas) + 64))
    return paths, norm_w


__all__ = [
    "CALIBRATION_DATASETS",
    "MIX_DEFAULT_WEIGHTS",
    "MIX_EXCLUDED_EVAL_FAMILIES",
    "MIX_SOURCES",
    "allocate_corpus_quotas",
    "extract_oasst1_messages",
    "find_ngram_overlaps",
    "materialize_mix_preset",
    "parse_mix_weights",
]
