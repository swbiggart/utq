# SPDX-License-Identifier: Apache-2.0
"""Text extraction, local/HF source loading, and path guards for `utq.pv_tuning.corpus`."""
from __future__ import annotations

import hashlib
import itertools
import json
import pathlib
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from .._core.paths import assert_safe_output_file, same_dir_path

HfDatasetLoader = Callable[[str], Sequence[Any]]


class CorpusGuardError(ValueError):
    """Raised when an output path or input-overlap safety guard is violated."""


class CorpusContaminationError(RuntimeError):
    """Raised when post-write audit detects any eval-split overlap in the output corpus."""


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def assert_corpus_output_allowed(
    out_path: str | pathlib.Path,
    *,
    context: str = "--out-jsonl",
    forbidden_inputs: Sequence[pathlib.Path] = (),
) -> pathlib.Path:
    """Validate safe output file path and reject overlap with any source or eval input path."""
    raw_s = str(out_path).strip()
    if not raw_s:
        raise CorpusGuardError(f"{context} must be a non-empty path")
    p = pathlib.Path(raw_s).expanduser()
    try:
        assert_safe_output_file(p, f"build_pv_corpus({context})")
    except ValueError as exc:
        raise CorpusGuardError(str(exc)) from exc
    if p.exists() and p.is_dir():
        raise CorpusGuardError(f"Refusing {context}={out_path!r}: output path is an existing directory.")
    res_p = p.resolve(strict=False)
    for inp in forbidden_inputs:
        inp_p = pathlib.Path(inp).expanduser()
        inp_res = inp_p.resolve(strict=False)
        if same_dir_path(p, inp_p) or res_p == inp_res or inp_res in res_p.parents or res_p in inp_res.parents:
            raise CorpusGuardError(f"Refusing {context}={out_path!r} (resolved={res_p}): overlaps input path {inp_res}.")
    return p


def _format_trajectory_messages(messages: Sequence[Any]) -> str:
    lines: list[str] = []
    for msg in messages:
        if isinstance(msg, str):
            if msg.strip():
                lines.append(msg.strip())
            continue
        if not isinstance(msg, Mapping):
            continue
        role = str(msg.get("role") or msg.get("from") or "turn").strip()
        content = msg.get("content") if msg.get("content") is not None else msg.get("value")
        parts: list[str] = []
        if isinstance(content, str) and content.strip():
            parts.append(content.strip())
        elif isinstance(content, list):
            for item in content:
                if isinstance(item, str) and item.strip():
                    parts.append(item.strip())
                elif isinstance(item, Mapping):
                    txt = item.get("text") or item.get("content")
                    if isinstance(txt, str) and txt.strip():
                        parts.append(txt.strip())
        tool_calls = msg.get("tool_calls")
        if isinstance(tool_calls, list) and tool_calls:
            parts.append("tool_calls=" + json.dumps(tool_calls, sort_keys=True, ensure_ascii=False))
        tool_name = msg.get("name") or msg.get("tool_name")
        if tool_name and role in ("tool", "function"):
            role = f"{role}:{tool_name}"
        if parts:
            lines.append(f"[{role}] " + "\n".join(parts))
    return "\n".join(lines).strip()


def extract_text_from_record(rec: Any) -> str | None:
    """Extract canonical text from a JSONL/JSON/HF record (plain text, prompt/response, or multi-turn)."""
    if isinstance(rec, str):
        return rec.strip() or None
    if not isinstance(rec, Mapping):
        return None
    for msg_key in ("messages", "conversations", "trajectory", "turns"):
        raw_msgs = rec.get(msg_key)
        if isinstance(raw_msgs, list) and raw_msgs:
            formatted = _format_trajectory_messages(raw_msgs)
            if formatted:
                return formatted
    for txt_key in ("text", "content", "document", "body", "code", "problem", "passage"):
        val = rec.get(txt_key)
        if isinstance(val, str) and val.strip():
            sol = rec.get("solution") or rec.get("generated_solution") or rec.get("answer")
            if txt_key == "problem" and isinstance(sol, str) and sol.strip():
                return f"{val.strip()}\n\n{sol.strip()}"
            return val.strip()
    inst = rec.get("instruction")
    if isinstance(inst, str) and inst.strip():
        inp = rec.get("input")
        head = f"{inst.strip()}\n\n{inp.strip()}" if (isinstance(inp, str) and inp.strip()) else inst.strip()
        resp = rec.get("output") or rec.get("response") or rec.get("completion") or rec.get("answer")
        return f"{head}\n\n{resp.strip()}" if (isinstance(resp, str) and resp.strip()) else head
    inputs = rec.get("inputs")
    if isinstance(inputs, str) and inputs.strip():
        targets = rec.get("targets")
        return f"{inputs.strip()}\n\n{targets.strip()}" if (isinstance(targets, str) and targets.strip()) else inputs.strip()
    chat = rec.get("chat")
    if isinstance(chat, str) and chat.strip():
        sys_s = rec.get("system")
        return f"{sys_s.strip()}\n\n{chat.strip()}" if (isinstance(sys_s, str) and sys_s.strip()) else chat.strip()
    prompt = rec.get("prompt") or rec.get("question")
    if isinstance(prompt, str) and prompt.strip():
        resp = rec.get("response") or rec.get("completion") or rec.get("output") or rec.get("answer")
        return f"{prompt.strip()}\n\n{resp.strip()}" if (isinstance(resp, str) and resp.strip()) else prompt.strip()
    return None


_BENIGN_SPLIT_META_KEYS: frozenset[str] = frozenset({
    "sha256", "panel_sha256", "resolved_panel_sha256", "doc_count",
    "name", "split", "description", "format", "version", "schema_version",
})


def _extract_texts_from_json_obj(
    obj: Any, *, base_dir: pathlib.Path, visited: set[pathlib.Path], strict_records: bool = False
) -> list[str]:
    texts: list[str] = []
    if isinstance(obj, str):
        return [obj.strip()] if obj.strip() else []
    if isinstance(obj, list):
        for i, item in enumerate(obj):
            if isinstance(item, Mapping):
                sub = _extract_texts_from_json_obj(
                    item, base_dir=base_dir, visited=visited, strict_records=strict_records
                )
                if sub:
                    texts.extend(sub)
                elif strict_records:
                    raise ValueError(
                        f"Unparseable eval record at list index {i}: unsupported schema {sorted(item.keys())}"
                    )
            elif (t := extract_text_from_record(item)):
                texts.append(t)
            elif strict_records:
                raise ValueError(f"Unparseable eval record at list index {i}: unsupported schema {type(item).__name__}")
        return texts
    if not isinstance(obj, Mapping):
        if strict_records:
            raise ValueError(f"Unparseable eval JSON root: unsupported type {type(obj).__name__}")
        return texts
    recognized = False
    if (direct := extract_text_from_record(obj)):
        recognized = True
        texts.append(direct)
    for lk in ("docs", "documents", "samples", "prompts", "items", "records", "entries", "data", "texts"):
        if lk not in obj:
            continue
        val = obj[lk]
        if direct and lk in ("data", "items") and not isinstance(val, list):
            continue
        recognized = True
        if isinstance(val, list):
            for i, item in enumerate(val):
                if isinstance(item, Mapping):
                    sub = _extract_texts_from_json_obj(
                        item, base_dir=base_dir, visited=visited, strict_records=strict_records
                    )
                    if sub:
                        texts.extend(sub)
                    elif strict_records:
                        raise ValueError(
                            f"Unparseable eval record at {lk}[{i}]: unsupported schema {sorted(item.keys())}"
                        )
                elif (t := extract_text_from_record(item)):
                    texts.append(t)
                elif strict_records:
                    raise ValueError(f"Unparseable eval record at {lk}[{i}]: unsupported schema {type(item).__name__}")
        elif strict_records:
            raise ValueError(f"Malformed eval container {lk!r}: expected list, got {type(val).__name__}")
    refs: list[str] = []
    for pk in ("corpus_path", "eval_corpus", "eval_path", "source_path", "jsonl_path", "prompts_path"):
        if pk not in obj:
            continue
        pval = obj[pk]
        if direct and pk == "source_path":
            if isinstance(pval, str) and pval.strip():
                cand = pathlib.Path(pval.strip()).expanduser()
                cand_r = (base_dir / cand).resolve(strict=False) if not cand.is_absolute() else cand.resolve(
                    strict=False
                )
                if cand_r.is_file():
                    recognized = True
                    refs.append(pval.strip())
            continue
        recognized = True
        if isinstance(pval, str) and pval.strip():
            refs.append(pval.strip())
        elif strict_records:
            raise ValueError(f"Malformed eval path reference {pk!r}: expected non-empty string")
    if "splits" in obj:
        recognized = True
        splits_obj = obj["splits"]
        if isinstance(splits_obj, Mapping):
            if strict_records and not splits_obj:
                raise ValueError("Malformed eval 'splits': mapping must not be empty")
            for sk, sv in splits_obj.items():
                split_before = len(texts)
                split_refs: list[str] = []
                if isinstance(sv, str):
                    if sv.strip():
                        split_refs.append(sv.strip())
                    elif strict_records:
                        raise ValueError(f"Malformed eval split {sk!r}: empty path string")
                elif isinstance(sv, Mapping):
                    for pk in ("path", "corpus_path", "jsonl_path"):
                        if pk not in sv:
                            continue
                        pv = sv[pk]
                        if isinstance(pv, str) and pv.strip():
                            split_refs.append(pv.strip())
                        elif strict_records:
                            raise ValueError(f"Malformed eval split {sk!r}.{pk}: expected non-empty string")
                    skip_k = {"path", "corpus_path", "jsonl_path"} | (_BENIGN_SPLIT_META_KEYS if split_refs else set())
                    rem_sv = {k: v for k, v in sv.items() if k not in skip_k}
                    if rem_sv:
                        texts.extend(
                            _extract_texts_from_json_obj(
                                rem_sv, base_dir=base_dir, visited=visited, strict_records=strict_records
                            )
                        )
                    elif not split_refs and strict_records:
                        raise ValueError(f"Malformed eval split {sk!r}: empty split mapping")
                elif isinstance(sv, list):
                    if strict_records and not sv:
                        raise ValueError(f"Malformed eval split {sk!r}: empty split list")
                    texts.extend(
                        _extract_texts_from_json_obj(sv, base_dir=base_dir, visited=visited, strict_records=strict_records)
                    )
                elif strict_records:
                    raise ValueError(f"Malformed eval split {sk!r}: unsupported type {type(sv).__name__}")
                for ref_s in split_refs:
                    rp = pathlib.Path(ref_s).expanduser()
                    raw_rp = (base_dir / rp) if not rp.is_absolute() else rp
                    resolved_rp = raw_rp.resolve(strict=False)
                    if resolved_rp in visited:
                        if strict_records:
                            raise ValueError(f"Cyclic or duplicate eval file reference: {resolved_rp}")
                        continue
                    if not resolved_rp.is_file():
                        if strict_records:
                            raise FileNotFoundError(f"Referenced eval file not found: {resolved_rp}")
                        continue
                    texts.extend(load_texts_from_path(raw_rp, visited_paths=visited, strict_records=strict_records))
                if strict_records and len(texts) == split_before:
                    raise ValueError(f"Eval split {sk!r} yielded 0 documents under strict ingestion")
        elif strict_records:
            raise ValueError(f"Malformed eval 'splits': expected mapping, got {type(splits_obj).__name__}")
    for ref_s in refs:
        rp = pathlib.Path(ref_s).expanduser()
        raw_rp = (base_dir / rp) if not rp.is_absolute() else rp
        resolved_rp = raw_rp.resolve(strict=False)
        if resolved_rp in visited:
            if strict_records:
                raise ValueError(f"Cyclic or duplicate eval file reference: {resolved_rp}")
            continue
        if not resolved_rp.is_file():
            if strict_records:
                raise FileNotFoundError(f"Referenced eval file not found: {resolved_rp}")
            continue
        texts.extend(load_texts_from_path(raw_rp, visited_paths=visited, strict_records=strict_records))
    if strict_records and not recognized and not texts:
        raise ValueError(f"Unparseable eval JSON object: unsupported schema {sorted(obj.keys())}")
    return texts


def load_texts_from_path(
    path: str | pathlib.Path,
    *,
    visited_paths: set[pathlib.Path] | None = None,
    strict_records: bool = False,
) -> list[str]:
    """Load document texts from a local `.jsonl`, `.json`, or `.txt` file (or manifest)."""
    source = pathlib.Path(path).expanduser()
    p = source.resolve(strict=False)
    sfx = (source.suffix or p.suffix).lower()
    if not p.is_file():
        raise FileNotFoundError(f"Input corpus/eval file not found: {p}")
    visited = visited_paths if visited_paths is not None else set()
    if p in visited:
        return []
    visited.add(p)
    raw = p.read_text(encoding="utf-8")
    if sfx == ".jsonl":
        out: list[str] = []
        for lineno, line in enumerate(raw.splitlines(), start=1):
            st = line.strip()
            if not st:
                continue
            try:
                rec = json.loads(st)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {p}:{lineno}: {exc}") from exc
            if isinstance(rec, (Mapping, list)):
                try:
                    sub = _extract_texts_from_json_obj(
                        rec, base_dir=p.parent, visited=visited, strict_records=strict_records
                    )
                except ValueError as exc:
                    if strict_records:
                        raise ValueError(f"Unparseable eval record at {p}:{lineno}: {exc}") from exc
                    continue
                if sub:
                    out.extend(sub)
                elif strict_records:
                    schema = sorted(rec.keys()) if isinstance(rec, Mapping) else type(rec).__name__
                    raise ValueError(f"Unparseable eval record at {p}:{lineno}: unsupported schema {schema}")
            elif (t := extract_text_from_record(rec)):
                out.append(t)
            elif strict_records:
                raise ValueError(
                    f"Unparseable eval record at {p}:{lineno}: unsupported schema {type(rec).__name__}"
                )
        return out
    if sfx == ".json":
        return _extract_texts_from_json_obj(
            json.loads(raw), base_dir=p.parent, visited=visited, strict_records=strict_records
        )
    blocks = [blk.strip() for blk in re.split(r"\n\s*\n+", raw) if blk.strip()]
    return blocks if blocks else ([raw.strip()] if raw.strip() else [])


def default_hf_dataset_loader(spec: str, *, max_rows: int = 4096) -> list[Any]:
    """Lazy streaming `datasets` loader for `hf:<repo>[:<config>[:<split>]]` capped at `max_rows`."""
    if not spec.startswith("hf:"):
        raise ValueError(f"Expected 'hf:' prefix for HF dataset spec, got {spec!r}")
    body = spec[3:].strip()
    if not body:
        raise ValueError("Empty Hugging Face dataset spec after 'hf:'")
    parts = body.split(":")
    repo = parts[0].strip()
    cfg = parts[1].strip() if len(parts) >= 2 and parts[1].strip() else None
    split = parts[2].strip() if len(parts) >= 3 and parts[2].strip() else "train"
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError("Loading 'hf:' sources requires `datasets`; install it or pass local files.") from exc
    cap = max(1, int(max_rows))
    return list(itertools.islice(load_dataset(repo, cfg, split=split, streaming=True), cap))


def load_source_texts(
    spec: str,
    *,
    hf_loader: HfDatasetLoader | None = None,
    max_hf_rows: int = 4096,
) -> tuple[list[str], str, pathlib.Path | None]:
    if spec.startswith("hf:"):
        rows = default_hf_dataset_loader(spec, max_rows=max_hf_rows) if hf_loader is None else hf_loader(spec)
        texts: list[str] = []
        h = hashlib.sha256((spec + "\x00").encode("utf-8"))
        for rec in rows:
            if (t := extract_text_from_record(rec)):
                texts.append(t)
                h.update(t.encode("utf-8") + b"\n")
        return texts, h.hexdigest(), None
    p = pathlib.Path(spec).expanduser().resolve(strict=False)
    return load_texts_from_path(p), sha256_file(p), p


__all__ = [
    "CorpusContaminationError",
    "CorpusGuardError",
    "HfDatasetLoader",
    "assert_corpus_output_allowed",
    "default_hf_dataset_loader",
    "extract_text_from_record",
    "load_source_texts",
    "load_texts_from_path",
    "sha256_file",
]
